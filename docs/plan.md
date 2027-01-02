# Blind-spot baseline network for SiLo: plan

Written 2026-11-14 and updated the same day with the decisions at the end and the resolved training target.

Goal: replace the baseline that SiLo uses to localize sources with a network that predicts each pixel's baseline from pixels distant in space and time. The baseline should not rise when there is an event, and the network should also give a calibrated, time-varying noise estimate for Z-scoring. Later, the same baseline could seed GIAnT's fit. The project lives in a new repository, and training data are produced on Code Ocean.

## What SiLo does now

`localizeSources_vIM` (called by `loadAndProcessTrialAsync` for every trial) works on the 80 Hz registered movie:

1. **Smooth:** a moving mean over 8 frames (half of `denoiseWindow_s` = 0.2 s), weighted by SLAP2's per-frame variance factor `varFacDS`.
2. **Baseline:** a moving median over `baselineWindow_Glu_s` = 4 s (320 frames).
3. **Noise model:** σ = √(Vk·baseline·varFac + Vb). Vb and Vk are fitted on the first 500 frames, and Vb is inflated by the fudge factor `VIF` = 1.67.
4. **Detect:** the Z-score is passed through an exponential matched filter (τ = 24 ms), then a difference-of-Gaussians filter (σ = 1.33 px), then non-maximum suppression. That builds the activity image whose peaks become sources.

The network would replace steps 1–3: its two outputs, the baseline μ and the noise σ, take the place of `IMb` and `stdIM`.

## Measurements behind the numbers below

All from one session: 780125 Neuron1 2025-03-14, path 1, trial 10 (80 Hz, 320 × 845 px, 2253 frames, 36,498 valid pixels), plus that session's GIAnT outputs. The training target was built as the 80 Hz movie minus GIAnT's activity: per-trial footprints × `dF_denoised`, resampled from 200 to 80 Hz. Scripts: `tools/measure/`.

| Quantity | Value | What it sets |
|---|---|---|
| Footprint radius holding 90% / 95% of the mass | 3.1 / 3.5 px | spatial blind spot |
| Event time course (channel 1, event-triggered average) | peak at +5 ms, below 10% of peak by +90 ms (7 frames at 80 Hz) | temporal blind spot |
| Activity at source peak pixels | above 10% of baseline in 72% of 80 Hz frames; mean 45% of baseline; 11 events/s per source (median) | events are dense, so the context always contains them |
| Noise correlation, space (fast residual) | 0.41 one column away, 0.27 one row away, 0.12 diagonal, ≤ 0.08 at 2 px | the blind spot must also hide correlated noise |
| Noise correlation, time | 0.59 at lag 1, 0.13 at lag 2 | the 80 Hz frames are formed with a kernel wider than one frame |
| Noise level | variance ≈ 6.6 × mean; a few photons per pixel per frame | count statistics, not Gaussian, on dim pixels |
| Event bias of today's baseline at source peak pixels | +42% (10th–90th percentile +23% to +72%) higher than the same filter on the residual; r = 0.91 with activity level | the problem to fix |
| Same, with GIAnT's `splitFreq` lower envelope instead | −2% (−12% to +8%) at source peaks, but 0.31× the moving median on the dimmest pixels | not a fix: localization gets worse (see Phase 0) |
| Residual 0.2–4 s component on footprint pixels | std 32% of mean, two thirds of it photon noise | how much the baseline moves beyond noise |
| Its spatial correlation | 0.29 at 1–2 px (mostly correlated noise), 0.027 at 2–4 px, ≤ 0.013 beyond 4 px | there is little shared fast background |
| Residual > 4 s component, spatial correlation | 0.51 (1–2 px), 0.23 (2–4), 0.07 (4–8), 0.03–0.05 (8–64), 0.02 (64–128) | slow drifts are shared over tens of pixels |
| Linear blind-spot predictors of the 0.2 s-smoothed residual (R², ceiling ≈ 0.33 from noise) | same pixel, 0.2–2 s away: 0.14; mean of pixels 4–128 px away, same time: 0.003; all combined: 0.17 | most of the predictable baseline is temporal |
| Global (whole-field) component of the 0.2–4 s band | R² ≈ 0 | no need for a big same-time spatial context on these data |
| Channel 2 | event-locked (peak dF/F 1.6 at +15 ms); band correlation with channel 1 at the same pixel 0.01 | not a clean background reference; leave it out of v1 |
| Activity → 80 Hz alignment | resolved: a boxcar window gave slope 0.69. The movie's own `getImages` kernel (weights exp(−&#124;Δline&#124;/dt), dt = 134 lines) gives 0.80; adding the trial's sub-pixel offset gives 0.90; adding a 0.5–0.75 px blur of the footprints gives 0.97–1.00. Flux in a 4 px disk has slope 0.95–0.99 (r 0.87–0.89), so the units agree | the export applies all three per trial and records them with QC |

Caveat: these are one trial of one session. Phase 0 repeats them on more sessions.

## Answers to the four questions

### Blind spot and context

| | Hidden (blind spot) | Seen (context) |
|---|---|---|
| Space | 9 × 9 px box (radius 4) | 65 × 65 px patch (±32), plus per-frame whole-field features |
| Time | ±8 frames (±100 ms) | ±256 frames (±3.2 s); the far part can be at reduced time resolution |

- **Radius 4 px** covers 95% of a footprint (3.5 px) and all of the noise correlation (≤ 2 px).
- **±8 frames** follows from the event's extent. An event that affects frame t starts between t−7 and t+1, and is visible from 1 frame before its onset to 7 after. Hiding all of it takes ±8 frames, which also covers the 2-frame noise correlation.
  The same rule for another indicator: gap = 1 + ceil(3.6 τ · 80 Hz). iGluSnFR4s (τ = 153 ms, 2026-12-23) gives ±46 frames (±575 ms), with `--event_margin 46`; the checkpoint records its indicator (README, "Indicator metadata and slower indicators").
- **The blind spot is a box in space × time, not a slab.** Pixels inside the 9 × 9 box are visible more than 8 frames away. That matters, because the most informative pixels for the slow baseline are the pixel itself and its immediate neighbours (slow-component correlation 0.5 at 1–2 px).
- **±3.2 s of time** covers the 1–4 s fluctuations that temporal context predicts. Predictive value peaked with context out to 2 s, and today's baseline window is 4 s.
- **±32 px of space** covers the spatially shared slow drifts (correlation 0.03–0.07 out to 64 px). Global changes such as z-drift, laser power or bleaching go in as cheap per-frame features: field mean, motion offsets, `recNegErr`, mean `varFacDS`.
- **Ablate:** radius 2–5, gap ±3/5/8/12, time context ±64/128/256/512, space context ±8/16/32/64.

### Architecture

Build the blind spot into the network, so that one forward pass predicts every pixel. Masking-based training (Noise2Void-style) would need hundreds of inference passes for a blind spot this large.

The context is the complement of the box: everything outside it. That is the union of six half-spaces:

- **Past branch:** frames ≤ t−9, all pixels in the patch.
- **Future branch:** frames ≥ t+9, all pixels.
- **Four spatial branches:** pixels more than 4 px above, below, left or right, at any frame. These use half-plane convolutions as in Laine et al. 2019, with a 4 px offset, and share weights through 90° rotations.

Each branch is built from convolutions whose receptive field stays inside its half-space:

- **Time:** causal, dilated temporal convolutions (kernel 3, dilations 1…128, about 510 frames of reach), with the output shifted by 9 frames.
- **Space:** a per-frame 2-D encoder that downsamples by 4×, so the temporal stacks run on small feature maps.

The branches meet only in 1 × 1 × 1 layers, which keeps the blind spot exact. A unit test checks that the gradient of each output with respect to every input inside its box is exactly zero.

Build it in stages, because the measurements say most of the gain is temporal:

| Version | Context | Expected value on 780125 |
|---|---|---|
| v0 | one pixel's own trace, ±8-frame gap | the bulk of the temporal gain; very cheap |
| v1 | past + future branches over the whole patch (a slab: all pixels hidden within ±8 frames) | adds the shared slow drifts; still cheap |
| v2 | + the four spatial branches (the full box) | uses pixels farther away at the same time; worth it only if some datasets have a shared fast background (neuropil, hemodynamics, motion artefacts) |

**Inputs:**
- the activity channel, in counts divided by a per-trial scale;
- the trial mean image, as a static channel;
- `varFacDS`;
- the valid / NaN mask and discarded-frame mask;
- per-frame scalars (motion offsets, `recNegErr`, field mean).

**Outputs:**
- the baseline μ, as a positive multiplier on the mean image;
- the noise σ², parametrized as (g·μ + v₀)·exp(s). The network learns g, v₀ and the per-pixel, per-frame correction s, so the Poisson-like default is built in.

### Loss

- **Target:** the residual at the centre pixel, R = Y₈₀ − a·H·X₈₀, at every valid pixel and frame. The architecture provides the blind spot, so no random masking is needed.
- **Likelihood:** heteroscedastic, either Gaussian NLL with β = 0.5 (β-NLL, so the variance head doesn't stall learning of the mean) or Student-t NLL with learned ν. Unfitted events give the residual a heavy positive tail, and Student-t is robust to it. Under symmetric zero-mean noise the mean head converges to E[baseline | context], which is the quantity wanted.
- **Loss mask:**
  - Exclude NaN and discarded frames.
  - Include footprint-support pixels and unlabelled (off-dendrite) pixels.
  - Down-weight or exclude labelled pixels outside every footprint. On 780125 that is 60% of labelled pixels, and their residual still contains activity that GIAnT never fitted.
  - Keep trial edges, with a padding mask: trial ends are where today's baseline fails worst (issue #17).
- **Ablations:** Gaussian vs Student-t; a mixture (noise + positive exponential event component), which would also give an event posterior; and the mask choices above.

### Time-varying uncertainty

Yes: the σ² head trained by NLL is exactly that.

- **Expected drivers:** μ itself (count statistics); frames near motion or discards; partially sampled pixels; and baseline uncertainty near trial edges and gaps. `varFacDS` barely varies within a trial on 780125 (CV 0.04 per pixel), so expect μ to explain most of it. A free correction s has to earn its place with better held-out NLL and calibration.
- **Correlated noise in the matched filter:** the 80 Hz noise is correlated in time (0.59 at lag 1), so filtered Z-scores don't have unit variance. Today's `VIF` = 1.67 absorbs this ad hoc. With a calibrated per-frame σ and a per-session noise autocorrelation (cheap to measure), the variance after the τ = 24 ms filter can be computed exactly, and `VIF` dropped.
- **Calibration checks:** on frames GIAnT marks inactive, Z should have mean 0 and variance 1. Coverage should be right at ±2σ and ±3σ. The activity-image peak threshold (`peakth` = 8) should then mean the same thing on every dataset.

## Phases

**Phase 0: headroom and target construction (in GIAnT and scratch; no new repo yet)**
1. **Cheap comparator. Done; it lost.** I added a `splitFreq` option to `localizeSources_vIM` (GIAnT branch `localize-splitfreq-baseline`, f8c24ef, local) and scored localization with `tools/localization_eval/`.
   - **Simulations:** median F1 drops from 0.712 to 0.620 (sims 1 and 2, two 180 s windows each; the other 10 simulations' movies aren't on this machine). It is worse at every threshold.
   - **780125:** fewer sources match the final GIAnT run.
   - **Why:** the lower envelope is far too low on dim pixels (0.31× the moving median), which skews the Z-scores.
   - **Consequence:** the moving median is the comparator. Any replacement must be unbiased at low counts as well as robust to events.
2. **Fix the target. Done.** The 0.69 slope came from three mismatches between my resampling and the way the 80 Hz movie is made (see the alignment row above). Two 780125 trials now give peak slopes of 0.97 and 1.00, with the event-triggered residual at 6% and 17% of the movie's.
3. **Repeat the scale measurements** on 3–5 more sessions (other mice, depths and brightness) to confirm the blind spot and context sizes.

**Phase 1: repository and data on Code Ocean**
- **Repository layout** (as built; the repository is itself a Code Ocean capsule, see README.md):
  - `code/matlab/exportF0TrainingData.m` runs right after SiLo, where the footprints, offsets and frame lines are all at hand. Per trial it writes chunked HDF5 with: the 80 Hz movie (channel 1 by default), the activity on the trial's grid, masks, the variance factor and per-frame scalars.
  - `code/slap2_f0/` holds the reader, window sampler, models, losses and training loop. Prediction and evaluation are still to come.
  - `code/tests/` holds the blind-spot exactness test, likelihood tests and a reader test.
  - `code/run`, `code/run_export.m`, `environment/` and `metadata/` make up the data capsule.
- **Data capsule:** reuses the integration-test capsule's SLAP2 path (`buildTrialTableSLAP2` → `MultiRoiRegistration` → `SILo`) at a pinned GIAnT commit, then the export.
- **Pin the GIAnT version first.** The target inherits GIAnT's split between baseline and activity, so pin the version first: after #40 (penalized-spline baseline) is merged.
- **Volume:** about 36k valid pixels × 2253 frames per trial → about 330 MB per trial in float16 for input + target. That is about 10 GB per session (15 trials × 2 paths), or about 300 GB for 30 sessions.
- **Diversity over volume:** aim for at least 10 mice, both paths, and a range of depths, brightness and motion. Hold out whole mice for testing.

**Phase 2: training (PyTorch, GPU capsule)**
- Train v0 → v1 (→ v2 if warranted) on 64 × 64 × 513-frame patches, with mixed precision.
- Augment with flips and gain scaling. No 90° rotations of the input for v0/v1: SLAP2 noise is anisotropic (0.41 along a row, 0.27 along a column).
- Run the ablations listed above.

**Phase 3: evaluation**
- **Simulations, which have a true baseline:** baseline error near and away from events, and Z-score calibration.
- **Localization:** today's moving median vs the network, with `tools/localization_eval/`, on the simulations (ground-truth F1, position error) and on real data (agreement with final sources, cross-trial stability, SNR of the resulting sources). All 12 simulations need their movies, from `s3://aind-scratch-data/iGluSnFR_simulations_default/` (about 35 GB) or on Code Ocean.
- **Runtime:** per trial, on GPU and CPU.

**Phase 4: integration**
- **v1 of the integration:** a Python `predict` step after registration writes `*_BASELINE-80Hz.h5` (μ, σ) next to the registered movie. SiLo uses it when present, behind a parameter. That avoids a Deep Learning Toolbox dependency; an ONNX import into MATLAB can come later.
- **Optionally:** upsample μ to 200 Hz to initialize `fitB`.
- **Retrain once** on targets regenerated with the improved localization, since the targets depend on GIAnT's fits.

## Risks

- **Headroom.** The moving median's event bias (+42% at source peaks) is not simply harmful: the obvious fix (`splitFreq`) made localization worse, because it traded that bias for a brightness-dependent one. The network has to remove the event bias while staying unbiased on dim pixels, and track 1–4 s fluctuations (R² ≈ 0.14–0.17 of a ≈ 0.33 ceiling with linear predictors), with calibrated σ. Phase 3 must show this improves localization over the moving median.
- **The target is GIAnT's definition of baseline.** With activity above 10% of baseline in 72% of frames at source peaks, the split between baseline and activity is model-dependent. The 0.69 gain is resolved. The per-trial QC (peak and disk slopes, event residual) flags trials where the activity doesn't line up with the movie.
- **Contaminated targets.** Activity outside fitted footprints stays in the residual. The loss mask and the robust likelihood handle it.
- **Domain shift** across indicators, microscopes and imaging settings. Track it with held-out mice and sessions.

## Decisions (2026-11-14)

1. **Repository:** AllenNeuralDynamics/slap2-F0-network.
2. **Sessions:** all iGluSnFR4 SLAP2 sessions in multiROI mode on `aind-open-data`, starting with the 4 integration-test sessions (780125_2025-03-14, 803121_2025-10-29, 878030_2026-08-28, 885233_2026-10-02).
   - A survey found 142 qualifying sessions from 33 mice, about 9 TB of raw data.
   - The list and the criteria are in `sessions/`.
3. **GIAnT version:** #40 (penalized-spline baseline) is merged, so targets come from GIAnT main at or after d2fb85c.
4. **Integration:** a Python step that writes baseline and noise files next to the registered movies.

## Results: first training run and the ceiling (2026-11-14)

**Training run c9f8664e** (4 sessions, 878030 held out, 4000 steps, Student-t loss): negative.
- On the held-out session the network's baseline is worse than the mean image it starts from: MSE 6.40 vs 5.50. SiLo's moving median scores 5.65.
- Validation NLL rose from 1.85 (untrained) to 2.01. The network predicts too low, z mean +0.3.
- Training loss was flat at about 1.8 the whole time; the early "rise" is the running average warming up from the first batch. `train.py` now also evaluates fixed training windows (`tr_*` columns), to tell "learns nothing" from "doesn't generalize".

**How much is there to learn?** `slap2-f0 ceiling` (`code/slap2_f0/ceiling.py`) compares reference baselines against the target on one trial per session (1493–2254 frames each). The numbers are MSE change vs the mean image, on 8-frame averages of the target (what SiLo Z-scores):

| session (scale) | pixels | oracle constant | oracle blind temporal | blind movie average | SiLo |
|---|---|---|---|---|---|
| 780125 (5.5) | support | −9.4% | −12.8% | −2.2% | −12.0% |
| | background | −0.4% | +1.6% | +2.0% | +7.7% |
| 803121 (9.1) | support | −7.4% | −8.2% | +0.2% | −7.6% |
| | background | −0.1% | +2.2% | +2.3% | +1.7% |
| 878030 (2.2) | support | −8.1% | −6.7% | +2.2% | −1.9% |
| | background | −0.1% | +2.5% | +2.5% | +12.1% |
| 885233 (3.9) | support | −11.0% | −9.7% | +1.5% | −6.1% |
| | background | −0.5% | +1.9% | +2.5% | +6.1% |

- **Oracle constant:** mean image minus mean activity. **Oracle blind temporal:** a blind-spot average of the residual itself. **Blind movie average:** the same average of the movie, events included.
- **Per frame** (the training loss), all of these shrink 3–4×: the oracle constant gains only 0.4–3.2% on loss pixels. Photon noise (under 1 photon per pixel per frame) dominates.
- **What can be learned:** excluding events on footprint pixels, worth 7–11% at the localization scale. Temporal drift adds little on these short trials. On background pixels the mean image is already optimal.
- **What SiLo loses:** the moving median reads low at low counts (by 0.09–0.49 of the trial scale), costing 2–12% on background, worst on the dimmest session.
- **Why the run failed:** a per-frame loss sees only a 1–3% effect. The Student-t likelihood pulls the location below the mean on skewed low-count data, the same failure as `splitFreq` and the median.
- **Naive event clipping fails the same way.** Leaving out frames 2σ above a whole-trial mean is biased low on background pixels by 0.15–0.45 (+11–16% MSE): it removes noise tails along with events. A replacement for the median has to be mean-unbiased at low counts.

## v2: simulator first (2026-11-15)

Decided after the ceiling analysis:
1. **Unbiased loss.** The baseline is fitted by squared error weighted by 1 / photon variance, which is minimized by the conditional mean. The noise head gets a Gaussian likelihood around the detached baseline.
2. **Start no worse than the best simple alternative.**
   - **Never worse at the start:** the baseline is the mean image plus a learned mix toward the blind window mean, times a learned correction. Mix and correction start at 0, so the untrained network predicts the mean image, and step 0 is a candidate for best.pt.
   - **Window statistics enter only at the output frame.** The blind window mean and variance (gap < |Δt| ≤ gap + 254) are computed inside the model and fed to the fusion layers there. A context frame's window would reach into the hidden frames, so they never go into the branches.
   - **Variance input:** the branches also see the trial's variance relative to photon noise. Pixels with events have more variance than photon noise explains.
3. **Pretrain on simulations, then fine-tune on real residuals.** A noise-free target removes the photon noise from the loss, which buried the 1–3% that can be learned in v1.
   - **Built on real trials:** the simulator keeps their geometry, brightness and events.
   - **Matched noise statistics:** gain, correlations at 1–2 frames and 1 pixel, long-average inflation and skew.
   - **Unlimited data:** each training window is a new virtual trial.
   - **Calibration:** simulations give exact bias and z calibration at every brightness.
   - **Drift:** kept modest (bleaching up to 5%, fluctuations up to 2%) because real trials show little.
4. **Per-trial gain.** The noise model uses each trial's measured variance/mean ratio. It is constant across trials but differs between sessions and paths (7.9–14.6 in the 80 Hz movie), which [GIAnT-MATLAB#45](https://github.com/AllenNeuralDynamics/GIAnT-MATLAB/issues/45) tracks.

The context window is noisy as a baseline but fine for Z-scores. Background pixels get 0.3–0.9 photons per frame, and correlated noise makes N frames worth about N/3 independent ones. Per-pixel relative SD: 8–16% for the 508-frame window (5–9% pooled over 3×3), 6–11% for the whole trial. In SiLo's 8-frame Z-scores this adds about 2% variance. Trials are 19–28 s, so longer windows can't help much; pooling along structure can.

**Simulator check** (`slap2-f0 simcheck`, one whole simulated trial per session, real / simulated):

| session | gain | ρ 1 frame | ρ 2 frames | ρ next row | ρ next column | F64 | skew |
|---|---|---|---|---|---|---|---|
| 780125 | 7.97 / 7.95 | 0.680 / 0.673 | 0.331 / 0.332 | 0.269 / 0.271 | 0.358 / 0.361 | 3.35 / 3.30 | 3.41 / 3.38 |
| 803121 | 10.74 / 10.65 | 0.503 / 0.506 | 0.180 / 0.171 | 0.236 / 0.238 | 0.377 / 0.380 | 2.49 / 2.38 | 2.69 / 2.71 |
| 878030 | 12.36 / 12.27 | 0.602 / 0.603 | 0.245 / 0.239 | 0.233 / 0.236 | 0.386 / 0.390 | 2.67 / 2.48 | 4.80 / 4.79 |
| 885233 | 9.79 / 9.73 | 0.667 / 0.671 | 0.315 / 0.315 | 0.243 / 0.246 | 0.377 / 0.380 | 3.06 / 2.83 | 3.60 / 3.57 |

The simulated F64 runs 2–8% low; the real background still holds some slow structure.

## v2 results (2026-11-15)

The run did 2557 steps of simulation pretraining (1.6 h) on 52 training trials, then 1442 steps of fine-tuning on real residuals (0.8 h, learning rate 5e-5). Session 878030 (19 trials) was held out. Numbers are 8-frame MSE change vs the mean image on 48 fixed validation windows.

| | support | background | all |
|---|---|---|---|
| held-out simulations, after pretraining | −19% (blind window: −31%) | −21% | −8% |
| real 878030, after pretraining only | −0.6% | +0.2% | +0.1% |
| real 878030, after fine-tuning | −1.4% | +0.2% | 0.0% |
| real 878030, SiLo | −5.6% | +11.1% | +8.7% |

- **Calibration:** z variance 0.98 on simulations and 0.98–0.99 on real data; z mean under 0.01.
- **Bias moved about the same in absolute terms.** On support pixels the bias went from −0.28 to −0.23 (trial-scale units) on simulations and from −0.32 to −0.28 on real data. The percentages differ because the real 8-frame target carries photon noise, which dominates its MSE.
- **The net is not near a limit.** On held-out simulations the plain blind window beats it on support pixels (−31% vs −19%). Fine-tuning was still improving steadily when it stopped (real support bias −0.28 → −0.24).
- **Per-frame loss can't pick checkpoints.** Real validation loss was 0.9731 at the start of fine-tuning and 0.9730 at the end, while support MSE improved by 1%.
- **Training is unstable.** Pretraining loss spiked to about 6·10⁴ at step 250. Real validation MSE jumped to 2.4–13 (vs 1.8) at 4 of 13 checkpoints and then recovered. Three outputs have too much room:
  - the mix toward the window mean is unbounded;
  - the multiplicative correction is clamped only at e^±5;
  - the variance-factor input is used raw.

## v3 results (2026-11-15)

v3 bounds the heads (mix in ±1, baseline correction 0.5–2×, noise correction about 20×, log variance factor clamped to ±3) and picks best.pt on 8-frame MSE vs the mean image, averaged over support and background. Two oracles that know the activity are now reported: the mean image minus the trial's mean activity (the best constant) and the blind window mean of movie − activity. The run did 4000 steps of simulation pretraining (2.4 h, all planned steps), then 1700 steps of fine-tuning on real residuals (0.9 h, learning rate 1e-4). Same split and validation windows as v2: session 878030 held out, 48 fixed windows, 8-frame MSE change vs the mean image.

| | support | background | all |
|---|---|---|---|
| held-out simulations, after pretraining | −83% | −51% | −40% |
| simulations, oracle (best constant) | −95% | −9% | −43% |
| simulations, oracle (blind window) | −84% | +168% | +43% |
| real 878030, after pretraining only | −6.4% | +0.5% | −0.6% |
| real 878030, after fine-tuning (best.pt, step 600) | −6.0% | 0.0% | −0.9% |
| real 878030, SiLo | −5.6% | +11.1% | +8.7% |
| real 878030, oracle (best constant) | −9.7% | −0.1% | −1.5% |
| real 878030, oracle (blind window) | −6.8% | +2.4% | +1.0% |

- **Stable.** No loss spikes in either phase, and validation moved smoothly at every checkpoint.
- **Longer pretraining did the work.** On held-out simulations the net now matches the blind-window oracle on support and beats the best constant on background, because it follows drift without the window's noise. Real support improved alongside simulated support up to step 2500–3000 (−6.6%), then held.
- **Pretraining alone beats SiLo on real support pixels** (−6.4% vs −5.6%) without SiLo's background penalty (+0.5% vs +11.1%). That is two thirds of the way to the best constant (−9.7%). It rests on one held-out session.
- **The simulator overshoots the bias correction for real data.** Real support bias went from −0.32 to +0.12 (crossing 0 at step 2500), while simulated bias settled at −0.04.
- **Fine-tuning on real data added nothing.** The selection score went from 0.9703 (pretrained start) to 0.9698 at best, a tie. Fine-tuning pulled the mix from 0.26 to about 0, brought real support bias back to −0.07, and lost much of the simulation skill (support −83% → −68%, background −51% → −1%).
- **Calibration:** z variance 0.95–1.0 and z mean under 0.02 on both data kinds.
- **The simulated "all" column is erratic** (+31% at step 1500, −40% at step 4000) because it includes labeled pixels outside every footprint. Those carry weight 1 in simulations and 0 on real data. After fine-tuning the net is 27% worse than the mean image on them in simulations.

## v3 on all four sessions (2026-11-15)

`slap2-f0 evaluate` scored both v3 checkpoints on 192 fixed windows per session. The pretrained network never saw real residuals, so every session is new to it (the trials of 780125, 803121 and 885233 served as simulation templates). The fine-tuned network trained on real residuals of 780125, 803121 and 885233; only 878030 is held out for it. Numbers are 8-frame MSE change vs the mean image, support / background.

| session | pretrained only | fine-tuned | SiLo | oracle (best constant) |
|---|---|---|---|---|
| 780125 | +15.9% / +3.7% | −6.9% / 0.0% | −9.0% / +8.6% | −11.7% / −0.4% |
| 803121 | +6.2% / +11.3% | −4.6% / +0.1% | −8.0% / +2.1% | −6.6% / 0.0% |
| 878030 | −5.0% / +0.6% | −5.2% / 0.0% | −4.6% / +10.9% | −8.2% / −0.1% |
| 885233 | −5.8% / +0.4% | −6.0% / −0.2% | −5.8% / +5.5% | −10.7% / −0.5% |

- **Pretraining alone does not carry over.** In 780125 and 803121 the pretrained network over-subtracts (support bias +0.25 and +0.12) and is worse than the mean image. Its noise is too low there too: z variance 1.24 and 1.23, against about 1.0 in the other two sessions and on simulations. The v3 conclusion that pretraining alone beats SiLo rested on 878030, one of the two sessions where it works.
- **Fine-tuning fixes it.** The fine-tuned network is never worse than the mean image on background and is 4.6–6.9% better on support. SiLo does better on support in 780125 and 803121, by 2–3 points, but costs 2–11% on background.
- **Cause: real residuals vary more than the simulator's photon noise, on bright pixels and at two time scales** (one trial per session, real vs simulated residual on bright labeled pixels):
  - fast: 10–30% more variance per frame, with the photon noise's time structure;
  - slow: means over 256 frames (3.2 s) vary 2–15× more than in simulations (15× in 780125), so the baseline itself moves over seconds.

  The excess is largest in the two brightest sessions, 780125 and 803121. It is not motion: it hardly depends on the mean image's gradient. Nor is it one shared factor: removing the frame-wide mean fluctuation leaves it unchanged. A network trained on photon-only simulations reads the extra spread as activity.
- **Confirmed by adding the measured excess to simulated windows.** The test used windows centred on support pixels of one trial per session, with the excess per-frame variance added to the movie as AR(1) noise. The pretrained network then over-subtracts on simulations too:

  | session | simulated | simulated + excess | real |
  |---|---|---|---|
  | 780125 | −0.02 | +0.19 | +0.10 |
  | 803121 | −0.02 | +0.35 | +0.30 |
  | 878030 | −0.02 | +0.37 | +0.26 |
  | 885233 | −0.08 | +0.13 | +0.00 |

  Values are support bias. Its correction below the mean image grows from 0.14–0.31 to 0.35–0.71, against 0.26–0.59 on real data.

## v4: the simulator adds the measured excess (2026-11-15)

- **Stats** add per-pixel residual variance of single frames and of 8- and 64-frame means.
- **The simulator splits each pixel's excess into two parts** (3×3-smoothed): a fast part that scales the photon noise, and a slow part added to the baseline as smooth fluctuations with time constants of 1–20 s.
- **Check on one trial per session:** real/simulated variance of 1-, 8- and 64-frame means on the brightest 10% of support pixels:

  | session | photon-only simulator | with the excess |
  |---|---|---|
  | 780125 | 1.25 / 1.37 / 2.23 | 1.07 / 1.10 / 1.25 |
  | 885233 | 1.13 / 1.24 / 1.44 | 1.04 / 1.11 / 1.17 |

  It is within about 10–20% elsewhere. Some variance at the 8-frame scale is still missing.
- **The run** repeats v3 (same split, steps and seed) with the new simulator, fine-tunes, and scores both checkpoints on all four sessions.

## v4 results (2026-11-15)

- **Pretraining on the excess-noise simulator now works in every session.** 8-frame MSE relative to the mean image on real windows, footprint support / background. 878030 is the held-out session; the fine-tuned scores for the other three are in-sample (fine-tuning trained on their real windows):

  | session | v3 pretrained | v4 pretrained | v3 fine-tuned | v4 fine-tuned | SiLo | oracle (support) |
  |---|---|---|---|---|---|---|
  | 780125 | +15.9 / +3.7 | −7.1 / +0.3 | −6.9 / 0.0 | −9.0 / −0.1 | −9.0 / +8.6 | −11.7 |
  | 803121 | +6.2 / +11.3 | −5.0 / +0.4 | −4.6 / +0.1 | −6.0 / 0.0 | −8.0 / +2.1 | −6.6 |
  | 878030 (held out) | −5.0 / +0.6 | −3.2 / +0.7 | −5.2 / 0.0 | −5.3 / +0.1 | −4.6 / +10.9 | −8.2 |
  | 885233 | −5.8 / +0.4 | −3.3 / +0.4 | −6.0 / −0.2 | −6.4 / −0.3 | −5.8 / +5.5 | −10.7 |

- **The excess removed the over-subtraction in the bright sessions** (780125, 803121). The pretrained network now beats the mean image everywhere and keeps the background flat.
- **It costs about 2 points on support in the dimmer sessions** (878030, 885233) compared with v3 pretrained.
- **v4 fine-tuned beats v3 fine-tuned on support in every session** (by 0.1–2.1 points) and ties on background. On the held-out session it beats SiLo on support (−5.3 vs −4.6), and on background by 11 points.
- **Calibration:** z variance 0.96–0.99 pretrained and 0.99–1.01 fine-tuned.
- **Bias on support** (target − baseline, in the trial's scale) on real windows:

  | | 780125 | 803121 | 878030 | 885233 |
  |---|---|---|---|---|
  | v4 pretrained | −0.18 | −0.08 | −0.15 | −0.15 |
  | v4 fine-tuned | −0.04 | +0.04 | −0.02 | −0.06 |
  | mean image | −0.33 | −0.12 | −0.29 | −0.20 |

  The pretrained baseline sits between the mean image and the true baseline, so it removes only about half of the mean activity. Fine-tuning removes most of the rest.

## GFP control: is the excess spillover? (2026-11-15)

- **Session:** 847983_2026-02-24_08-47-45, an EGFP mouse with no activity sensor (whether the label is CAAX-GFP is not confirmed). SiLo finds no sources, so the export writes zero activity and the residual is the movie itself. Settings: 180 s, 7 trials per path.
- **Code changes:**
  - In a trial with `nSources` 0, every valid pixel now has loss weight 1, since its activity is known to be zero.
  - `evaluate` adds a `lab_` class: labeled pixels outside every footprint.
  - The excess report adds a labeled class.
- **Fast excess is not from the sensor.** On dendrite pixels, GFP's single-frame residual variance exceeds photon noise by about as much as on the sensor sessions' footprint support at the same brightness, 5–30%. The excess grows with brightness, so it is multiplicative.
- **Slow excess is smaller in GFP at matched brightness.** At 64 frames GFP is at the low end, close to 803121 and 885233. 780125 and 878030 are well above it.
- **Regional modes remove most of GFP's slow excess.** The model fits brightness (laser, hemodynamics), xy shift and defocus blur (z motion) per frame and per 48-px block. The same fit removes all of 803121's slow excess but only part of 780125's.
- **780125's leftover excess is largest outside the footprints.** Labeled pixels outside every footprint carry more than footprint support at the same brightness. That fits activity GIAnT did not fit there, whether spillover or undetected synapses, which GFP cannot tell apart.

  Real residual variance over photon noise, at 1 / 8 / 64 / 256-frame means. One trial per session; motion model per 48-px block, fitted on half the pixels and tested on the other half:

  | session, pixels (brightness 12–30) | raw | after the motion model |
  |---|---|---|
  | GFP, labeled | 1.08 / 1.12 / 1.21 / 1.23 | 1.07 / 1.10 / 1.10 / 1.01 |
  | 780125, support | 1.02 / 1.11 / 1.47 / 1.90 | 1.01 / 1.07 / 1.19 / 1.23 |
  | 780125, labeled outside footprints | 1.18 / 1.36 / 1.86 / 2.05 | 1.15 / 1.29 / 1.51 / 1.41 |
  | 803121, labeled outside footprints | 1.05 / 1.10 / 1.26 / 1.22 | 1.03 / 1.02 / 1.00 / 0.90 |
  | 878030, labeled outside footprints | 1.16 / 1.27 / 1.55 / 1.23 | 1.15 / 1.25 / 1.39 / 1.16 |
  | 885233, support | 1.08 / 1.14 / 1.15 / 0.99 | 1.08 / 1.13 / 1.17 / 0.97 |

- **Session-wide excess** (`evaluate`'s report, session medians over trials; labeled pixels, 1 / 8 / 64 frames):

  | session | labeled | brightest 10%: fast, slow SD/mean, brightness |
  |---|---|---|
  | GFP 847983 | 1.09 / 1.14 / 1.22 | +0.13, 0.036, 7.7× scale |
  | 780125 | 1.23 / 1.37 / 1.76 | +0.78, 0.068, 26× |
  | 803121 | 1.01 / 1.10 / 1.37 | −0.07, 0.036, 18× |
  | 878030 | 1.11 / 1.20 / 1.24 | +0.13, 0.074, 5.2× |
  | 885233 | 1.07 / 1.13 / 1.18 | +0.07, 0.060, 5.1× |

- **Networks on GFP dendrites.** Bias (target − baseline) in the trial's scale, and 8-frame MSE relative to the mean image. With no activity, any bias is spurious ΔF:

  | baseline | bias, real | bias, simulated | 8-frame MSE, real | 8-frame MSE, simulated |
  |---|---|---|---|---|
  | v3 pretrained | +0.30 | +0.31 | +12.9% | +484% |
  | v3 fine-tuned | +0.26 | +0.25 | +7.5% | +223% |
  | v4 pretrained | +0.05 | +0.04 | +0.2% | −28% |
  | v4 fine-tuned | +0.19 | +0.18 | +3.7% | +94% |
  | SiLo (moving median) | +0.12 | +0.14 | −2.4% | +82% |
  | mean image | 0.00 | 0.00 | 0 | 0 |

  Background bias is about 0 for every network. The simulated GFP windows come from the v4 simulator, so they carry GFP's measured excess. Dendrites are 2.0× scale (median) to 2.8× (mean) here, so a bias of 0.19 is about 7–10% ΔF/F on a sample with no activity.
  - **v3 reads excess variance as activity.** It was trained without the excess, and its bias appears in simulated windows only because those now include the excess.
  - **v4 pretrained is nearly unbiased.** It has the smallest bias of all, and on simulated windows it beats the mean image by 28% while SiLo is 82% worse.
  - **Fine-tuning on the sensor sessions brings the bias back** (+0.19 for v4). On those sessions bright footprint pixels always carry activity, so the network learns to subtract a typical amount even where none is visible. That prior helps the average sensor-session score but biases quiet synapses.
  - **Remedies:** fine-tune with activity-free data in the mix (GFP sessions, where every pixel is an exact target), or with sims whose activity is randomly silenced per region. Keep a second GFP session held out to test it.
  - **On real GFP dendrites SiLo beats the mean image by 2.4% at 8 frames**, while v4 pretrained ties. Real dendrites carry slow fluctuations that a running median follows (motion and brightness modes, above), and the network does not yet track them on real data.

## v5: activity-free data in fine-tuning (2026-11-16)

**Where v4's GFP bias comes from.** Real fine-tuning windows weigh labeled pixels outside every footprint 0 (their residual holds activity GIAnT did not fit), so every bright pixel in the loss carries activity. The v4 evaluation on simulated windows of the sensor sessions shows the trade-off this sets up:

| v4 checkpoint | support bias, simulated | labeled outside footprints (no activity), simulated | GFP dendrites, real |
|---|---|---|---|
| pretrained | −0.11 to −0.17 (baseline too high) | +0.06 to +0.19 | +0.05 |
| fine-tuned | −0.05 to +0.00 | +0.19 to +0.37 (one session −0.17) | +0.19 |

Fine-tuning fixes the support pixels and moves every bright pixel's baseline down, including the ones without events.

**No second GFP session.** DocDB has one GFP session among its 310 SLAP2 records (847983, 2026-02-24). On the scratch share, 531 session folders from 2025 onward have metadata files, and only the same session mentions GFP; the `EGFP` folders there are from 2024. So GFP stays out of training, and is the test.

**Three fine-tuning variants**, each from the v4 pretrained checkpoint with v4's fine-tuning settings (1700 steps, lr 1e-4), GFP excluded (`--exclude`):

- **v5a, mix with silent regions:** half the windows simulated. 20% of virtual trials have no activity, and the rest lose it in 0–80% of the field, in smooth patches of 20–60 px (`--silent_trial 0.2 --silent_frac 0,0.8`). The footprint geometry then no longer says which pixels are active; only the events do.
- **v5b, mix without silent regions:** the control for v5a. Does simply keeping simulated windows in the mix (where unfitted labeled pixels weigh 1) undo the prior?
- **v5c, activity-subtracted real windows:** half the real windows get movie − activity as input, with the residual's mean and variance maps (`--subtract_frac 0.5`). This is real noise and excess on bright dendrites with no fitted events, and needs no simulator.

Validation adds held-out activity-free simulations (`--val_free`, `free_*`). best.pt is chosen on real support, real background and activity-free labeled pixels (`--select balanced_free`). The evaluation scores real, simulated and activity-free simulated windows of all five sessions (`--kinds real,sim,free`).

**Spatial context.** v1–v5 use the same model. Each output sees ±23 px (a 47 × 47 square, an upper bound; the effective field is concentrated near the centre) in frames more than 8 frames away. It sees ±254 frames beyond that gap in time, plus each pixel's own blind window mean and variance. Nothing from the 17 hidden frames reaches it, at any distance.

**Excitation-line profile check.** A change in the excitation line's intensity profile scales every pixel at the same position along the line by the same factor. It should therefore show up as residual correlation that stays flat along the scan direction and decays across it. Test: the spatial correlation of the standardized residual (movie − activity) after removing each frame's global mean, on labeled pixels (brightest 75%) of one local trial per session, along image rows and along image columns:

| session | 8-frame means, along rows: 16 / 32 / 64 px | along columns | 64-frame means, along rows | along columns |
|---|---|---|---|---|
| 780125 | 0.025 / 0.015 / −0.003 | 0.031 / 0.018 / 0.012 | 0.065 / 0.039 / 0.005 | 0.081 / 0.047 / 0.025 |
| 803121 | 0.065 / 0.058 / 0.002 | 0.046 / −0.004 / 0.034 | 0.095 / 0.070 / −0.110 | 0.080 / −0.020 / 0.124 |
| GFP 847983 | 0.000 / −0.001 / −0.009 | 0.001 / −0.008 / 0.005 | −0.004 / 0.002 / −0.021 | 0.005 / −0.016 / 0.019 |
| 878030 | 0.003 / −0.004 / 0.002 | −0.006 / 0.004 / −0.089 | −0.005 / −0.012 / −0.011 | 0.012 / 0.065 / −0.250 |
| 885233 | 0.024 / 0.002 / 0.009 | −0.010 / 0.057 / 0.000 | 0.056 / 0.035 / 0.004 | −0.058 / 0.091 / 0.000 |

- **No axis keeps its correlation.** Along both axes it falls to about 0 by 64 px; in GFP it is about 0 beyond 2 px.
- **Size limit.** A line-profile mode is at most about 1–2% of the residual variance of single frames, and of 64-frame means, along rows (where there are many pixel pairs).
- **The column values at 64 px are noisy.** The trials are only 223–573 rows tall, so few labeled pairs are 64 rows apart.
- **What remains is isotropic.** It is the shared slow component of the sensor sessions, about 0.05–0.1 at 16–32 px for 64-frame means, and it is smaller in GFP.
- **Noise anisotropy at 1 px.** Neighbouring pixels in the same row correlate more than neighbours in the same column (0.40–0.45 vs 0.24–0.31, background included). That is noise structure, which the simulator already models with separate row and column taps.
- **So the context stays isotropic.** If a line-profile mode appears in other sessions, it would argue for a long, thin context along the scan direction. With the slab blind spot, only its slow part (beyond 8 frames) could be predicted at all. Using same-frame pixels far along the line needs the box blind spot (v2 design above).

## v5 results (2026-11-16)

Evaluated on held-out windows of all five sessions (192 per session and kind). Support: mse8 against the true baseline, relative to the mean image: the mean over the four sensor sessions for real support, their range otherwise. Bias in scale units, positive = baseline too low.

| checkpoint | real support | real support bias | real background | GFP dendrites (real), bias | GFP dendrites, mse8 | simulated background |
|---|---|---|---|---|---|---|
| v4 pretrained | −4.7% | −0.08 to −0.18 | +0.3 to +0.7% | +0.049 | +0.3% | −23 to −26% |
| v4 fine-tuned | **−6.7%** | −0.06 to +0.04 | −0.3 to +0.1% | +0.191 | +3.8% | +16 to +36% |
| v5a, mix + silent regions | −5.5% | −0.09 to −0.18 | +0.1 to +0.3% | +0.034 | +0.1% | −18 to −22% |
| v5b, mix | −5.9% | −0.07 to −0.15 | +0.1 to +0.4% | +0.041 | +0.2% | −16 to −21% |
| v5c, activity-subtracted real | −4.7% | −0.11 to −0.23 | −0.2 to +0.0% | +0.029 | −0.0% | −2 to +15% |

- **All three remove the GFP bias.** It drops from +0.19 to +0.03–0.04, below the pretrained network's +0.05.
- **They keep only part of the fine-tuning gain on real support.** v5b keeps about 60% of it (−5.9% vs −4.7% pretrained and −6.7% fine-tuned), v5a about 40%, v5c none.
- **Support bias goes back to the pretrained level.** It is −0.07 to −0.15 again, where fine-tuning had brought it to about 0. With pixels hidden for 17 frames, the network cannot tell from its inputs which bright pixels have events under the gap. Lowering every bright pixel's baseline fixes support and biases event-free pixels. Simulated windows in the mix make it stop doing that.
- **Silent regions add nothing.** v5a matches v5b on GFP (+0.034 vs +0.041) and is slightly worse on support.
- **Activity-subtracted real windows break simulated windows.** v5c does best on real background and GFP, but on simulated background it falls to around the mean image (−2 to +15%), and in 780125 simulated labeled pixels get worse than the mean image (+65%, bias −0.51).
- **v6 fine-tunes with v5b's recipe:** half the windows simulated, no silent regions.

## v6: box blind spot (2026-11-16)

**Why.** Real frames carry fast brightness changes shared across the field, and a slab blind spot cannot see them: it hides every pixel of the 17 frames around the output. Measured on one local trial per session, X = movie − activity:

- **Shared fractional brightness** g(t) = Σ(X − M) / ΣM over bright pixels (M the trial mean). Its SD is noise-free: the covariance of left- and right-half pools cancels photon noise.
- **"Unseen by the slab"** = the 8-frame mean minus the blind window mean (8 < |dt| ≤ 254), which is what a pixel's own trace beyond the gap can predict.

| session | field-wide, per frame | field-wide, unseen by the slab | regional (48-px block minus field), per frame | regional, unseen | field-wide autocorrelation at 8 frames |
|---|---|---|---|---|---|
| 780125 | 4.7% | 2.7% | 3.8% | 2.2% | 0.73 |
| 803121 | 3.6% | 3.1% | 3.2% | 2.5% | 0.16 |
| GFP 847983 | 2.0% | 1.4% | 2.4% | 1.8% | 0.23 |
| 878030 | 4.1% | 3.7% | 2.7% | 2.8% | 0.54 |
| 885233 | 3.5% | 3.2% | 3.7% | 2.8% | 0.45 |

- **It is not activity.** The GFP control has it too.
- **Most of it is faster than the slab's reach.** In 803121 and GFP, autocorrelation is about 0.2 by 8 frames.
- **It matters for ΔF/F.** A 2–4% change shared by every synapse in a frame is a coherent ΔF/F error. A pixel's own photon noise is larger, but independent.
- **What same-frame context could gain.** Take the 8-frame residual that a pixel's own blind window cannot predict. The brightness change of the surrounding pixels at the same frames (a square minus the 9 × 9 box, any size from 8 px to the whole frame, coefficient about 1, fitted on half the pixels and scored on the other half) explains 6–7% of it in 780125 and 13–17% in 803121. In 803121 that is about all of its excess over photon noise. In the dimmer sessions it is small: 1–2% in 885233 and under 0.5% in 878030 and GFP, where photon noise dominates each pixel's residual.

**Model** (`box_radius`, see `model.py`). Hidden: |dt| ≤ 8, |dr| ≤ 4, |dc| ≤ 4, the 9 × 9 box of the original design (footprint radius 3.5 px, noise correlation ≤ 2 px). Visible: everything else, including the output frame beyond the box. Two parts are added to the slab model:

- **Half-plane branches** (Laine et al. 2019). Convolutions see rows ≤ r only: kernel 2 × 3 with top padding, and an aligned half-resolution path. The output is shifted down 5 rows. Four 90° rotations of the input share one trunk (24 channels, 5 blocks, spatial reach 22 px toward the half-plane), and the fusion layer gets each direction separately. In time they are symmetric with ±31 frames of reach, and run only on the output frames plus that reach. Slow changes stay the slab branches' job.
- **Pooled same-frame features.** For squares of half-width 8, 16, 32 and the whole window, minus the box: Σ valid·(movie − mean image) / Σ valid·mean image, in the output frame and over the 8 frames around it. They are computed with integral images, are exact, and cost little.

Checks:

- **Blindness:** a gradient test at every position of a small window confirms nothing inside the box reaches the output, and that the nearest pixels outside it, in the output frame, do.
- **Region crop:** cropping to the loss region gives the same outputs as the full window.
- **Warm start:** `load_compatible` loads a slab checkpoint with zero weights on the new fusion inputs, so the box model starts out computing exactly what the slab model did.
- **Window size:** the window stays 94 × 94 px (reach 23).

**Simulator.** `fast_global_sd` and `fast_field_sd` add fast multiplicative brightness changes to the drift factor: one field-wide process and 3 regional fields (15–60 px), with SDs drawn up to 6% and 4% and time constants of 1.5–20 frames. `evaluate --kinds fast` scores simulated windows with them.

**Training.** The GPU has 22 GB, and v4 already peaked at 18.3 GB with batch 2, so `--accum` runs 2 micro-batches of 1 window per optimizer step. On the CPU, one step of 1 window takes 65 s with the box, against 45 s without.

**Runs.** Pretraining starts from v4 pretrained, on simulations with the fast brightness changes (3000 steps, best.pt chosen on fast simulations). Fine-tuning then follows v5b (mix, half simulated with the fast changes, GFP excluded, 1700 steps).

## v6 pretraining results (2026-11-16)

Same evaluation as v5 (192 held-out windows per session and kind). Support: mean over the four sensor sessions; other columns: range over them.

| checkpoint | real support | real support bias | real background | GFP dendrites (real), bias | simulated support | fast-brightness simulations, support | fast, background |
|---|---|---|---|---|---|---|---|
| v4 pretrained | −4.7% | −0.08 to −0.18 | +0.3 to +0.7% | +0.049 | −33 to −45% | −30 to −42% | −21 to −24% |
| v4 fine-tuned | −6.7% | −0.06 to +0.04 | −0.3 to +0.1% | +0.191 | −47 to −54% | | |
| v5b | −5.9% | −0.07 to −0.15 | +0.1 to +0.4% | +0.041 | −42 to −52% | | |
| **v6 pretrained** | **−7.0%** | −0.06 to −0.11 | +0.2 to +0.7% | **+0.015** | −51 to −59% | −52 to −62% | −31 to −37% |

- **The box model beats every slab model on real support, with no real data in training.** Per session: −9.6% (780125), −7.1% (803121), −4.8% (878030), −6.3% (885233), against −7.1 / −5.0 / −3.2 / −3.3% for v4 pretrained. The gain is largest in the two sessions where same-frame context explained the most residual (780125, 803121), but it is there in all four.
- **Support bias shrinks** without the cost fine-tuning had. It drops to −0.06 to −0.11, and the GFP bias falls to +0.015, the lowest of any checkpoint. Same-frame neighbours tell the network when events are under the gap, so it no longer has to lower every bright pixel's baseline.
- **Simulated windows improve too, also without fast changes.** On activity-free labeled pixels it is about the same as v4 pretrained, slightly worse in 780125 and 878030.
- **Training:** 2.8 s per step (2 windows), peak 12.5 GB. best.pt is the last checkpoint (step 3000). Validation on fast simulations was still improving slowly; real support had been flat for the last 1000 steps.
- **A check for fine-tuning.** The real target is movie − GIAnT activity, and a source's footprint can reach past the box when the output pixel sits at its edge, so on real windows the visible pixels carry a little of the target's estimation noise. The pretrained network never saw real windows, so it cannot use this. After fine-tuning, the GFP session (no sources) and simulated windows are the clean comparison.

## v6 fine-tuning results (2026-11-16)

v6 pretrained, fine-tuned with v5b's recipe: half the windows real, half simulated with the fast brightness changes, GFP excluded, 1700 steps (best.pt at step 1200). Same evaluation as above.

| checkpoint | real support | real support bias | real background | GFP dendrites (real), bias | fast-brightness simulations, support | simulated background |
|---|---|---|---|---|---|---|
| v4 fine-tuned | −6.7% | −0.06 to +0.04 | −0.3 to +0.1% | +0.191 | | +16 to +36% |
| v5b | −5.9% | −0.07 to −0.15 | +0.1 to +0.4% | +0.041 | −39 to −50% | −16 to −21% |
| v6 pretrained | −7.0% | −0.06 to −0.11 | +0.2 to +0.7% | +0.015 | −52 to −62% | −28 to −32% |
| **v6 fine-tuned** | **−7.8%** | −0.05 to −0.11 | −0.2 to +0.4% | +0.033 | −57 to −69% | −23 to −28% |

- **Best on real support in every session:** −9.9% (780125), −8.9% (803121), −5.3% (878030, tied with v4 fine-tuned) and −7.2% (885233). The largest step from fine-tuning is in 803121 (−7.1% → −8.9%), the session where same-frame context explained the most residual.
- **Background now matches v4 fine-tuned** (−0.2 to +0.4%), and the GFP bias stays small (+0.033, against +0.19 for v4 fine-tuned).
- **No sign of a target leak.** On real windows the target is movie − GIAnT activity, and a footprint can reach past the box (see v6 pretraining). The GFP session has no sources, so its target is the movie itself: there v6 fine-tuned scores −0.2% against v6 pretrained's +0.0%, no gain from a leak. On simulated support, where the target is exact, fine-tuning also improves (−57 to −61% against −51 to −59%).
- **Costs:** simulated background loses a few points against v6 pretrained (still better than v5b). Activity-free labeled pixels of 780125 simulations get worse (−13% against −45%, bias −0.24), as they did for v5b.
- **v6 fine-tuned is the best network so far.**

## Viewer, and a flaw in an input (2026-11-16)

`slap2-f0 predict` runs checkpoints over whole trials in their training geometry, and `slap2-f0 view` shows data, data − activity, and each model's baseline and residual frame by frame, with zoom and pixel traces (README, "Viewing baselines"). What it showed on one trial per session:

- **Discarded frames.** 780125's trial loses long stretches to motion (up to a third of the frames in places). On discarded frames the movie has no data and the networks' outputs mean nothing (v6 swings by ±500 counts); no loss ever covered them. The viewer blanks them.
- **Fast tracking.** On a soma pixel in 780125, between the gaps, v6 follows part of the fast (0.1–0.3 s) swings of data − activity, by ±100–150 counts, where v5b and SiLo stay flat.

**The variance-factor input saturates.** `make_inputs` divides SiLo's variance factor by its median over the window, and unimaged pixels are 0 there. When less than half of the window is imaged, the median is 0, and the input clamps at its maximum on every imaged pixel. That happens in 34% (780125), 94% (803121), 78% (878030) and 100% (885233, GFP) of 94 × 94 training windows, so for most windows this input carries nothing. Every checkpoint so far was trained this way, so predictions with the training geometry reproduce it. The fix is a median over imaged pixels only, which needs retraining.

## Variance-factor fix (2026-11-16)

`TrialFile.varfac` is now relative to its median over the trial's imaged pixels, and the network takes its log as it is (`ModelConfig.varfac_norm = "trial"`; pixels without a factor get 0). The input is the same in every window, so a slab model's full-trial output no longer depends on the tiling at all. On the five viewer trials the new input spans −0.5 to +1.1 (780125, 803121) and stays near 0 elsewhere, and it never saturates.

- **Old checkpoints:** those saved before the field load as `"window"` and get exactly the inputs they were trained on (2e-7 on real windows).
- **Warm starts:** `train --init` from such a checkpoint folds the old variance-factor weights into the validity flag and biases of the pointwise input layers (`adapt_varfac_input`), so the warm start computes what it did in saturated windows; tested on a box model.

Six runs, all with v5b's fine-tuning recipe after the simulation stage (half real windows, half simulated with fast brightness changes, GFP held out), evaluated on real, simulated, activity-free and fast-brightness windows:

| run | starts from | input | simulation stage | spatial reach |
|---|---|---|---|---|
| v6r | v6 pretrained (folded) | trial median | 3000 steps | 23 px |
| v6c (control) | v6 pretrained | window median (old) | 3000 steps | 23 px |
| v6s | scratch | trial median | 5530 steps (the 4.8 h cap) | 23 px |
| v6f | v6 pretrained (folded) | trial median | 3000 steps | 14 px (all spatial dilations 1) |
| v6d | v6 pretrained (folded) | trial median | 3000 steps | 23 px; baseline correction cap 3 instead of 0.7 (see the localization results) |
| v6k | v6r pretrained | trial median | 2500 steps, with dark sources (`--dark_frac 0,0.3`, also in fine-tuning) | 23 px |

v6c gets the same extra training as v6r with the old input, so v6r − v6c is the effect of the fix; v6f is the faster architecture, and v6d and v6k address the dark-pixel sources found in localization (below).

**Results.** 8-frame MSE against the mean image on real support pixels (four sensor sessions, evaluated as before), background, the GFP session's bias, and simulations with fast brightness changes:

| checkpoint | real support, mean (780125, 803121, 878030, 885233) | real background | GFP bias | fast sims: support / background / activity-free labeled |
|---|---|---|---|---|
| v6 fine-tuned (before) | −7.8% (−9.9, −8.9, −5.3, −7.2) | −0.2 to +0.4% | +0.033 | −57 to −69% / −26 to −32% / −21 to −71% |
| **v6r pretrained** | **−7.9%** (−9.8, −9.2, −5.0, −7.5) | +0.1 to +0.7% | +0.020 | −63 to −70% / −32 to −41% / −30 to −78% |
| v6r fine-tuned | −7.2% (−10.1, −5.6, −5.5, −7.7) | −0.2 to +0.3% | +0.080 | −60 to −63% / −32 to −37% / +15 to −33% |
| v6c pretrained (old input) | −7.6% (−10.0, −8.1, −4.9, −7.5) | +0.1 to +0.8% | +0.029 | −64 to −68% / −31 to −42% / −26 to −77% |
| v6c fine-tuned (old input) | −7.8% (−10.1, −7.7, −5.5, −7.8) | −0.2 to +0.4% | +0.091 | −61 to −69% / −31 to −37% / −11 to −55% |
| v6f (reach 14) | −7.3% (−9.4, −7.6, −4.8, −7.5) | +0.1 to +0.9% | −0.003 | −61 to −69% / −27 to −41% / −24 to −77% |
| v6s pretrained (scratch, 5530 steps) | −7.2% (−10.1, −5.4, −5.4, −7.7) | +0.1 to +0.6% | +0.021 | −55 to −68% / −31 to −40% / −28 to −59% |
| **v6s fine-tuned** | **−8.3%** (−11.2, −8.1, −5.5, −8.3) | −0.2 to +0.3% | +0.090 | −60 to −68% / −23 to −37% / −28 to −65% |
| v6d pretrained (cap 3) | −7.9% (−9.8, −9.1, −5.0, −7.6) | +0.1 to +0.7% | +0.014 | −63 to −69% / −32 to −41% / −28 to −78% |
| v6d fine-tuned (cap 3) | −7.5% (−10.2, −6.4, −5.5, −7.7) | −0.2 to +0.4% | +0.078 | −60 to −66% / −31 to −37% / +10 to −39% |
| v6k (dark sources) | both stages kept step 0, so its best checkpoints are v6r pretrained (same numbers); see the localization results for its last checkpoint | | | |

- **The fix is worth little on its own:** v6r against v6c, same training, −7.9% against −7.6% pretrained. The variance-ratio input already carried most of what the variance factor says (pixels with more variance than photon noise).
- **More simulation training is what helped:** 3000 more steps took v6 pretrained from −7.0% to −7.9% on real support with no real data, as good as v6 fine-tuned, and better on every simulated class.
- **After a warm-started simulation stage, fine-tuning adds nothing reliable.** Its validation is flat after 300 steps (real support −6.9 to −7.1% on the 48 validation windows), and the selection metric moves with noise in the activity-free labeled-pixel bias, so the chosen step is arbitrary. In v6r it picked a step that is worse on 803121 (−5.6%) and on activity-free labeled pixels (bias up to +0.7 in simulations; GFP +0.08), so v6r's best checkpoint is the pretrained one (data asset mount `f0v6r_run`, `train/best.pt`).
- **From scratch (v6s)**, 5530 simulation steps in the 4.8 h cap reach −7.2% (less than v6r's warm-started −7.9%), but here fine-tuning helps, to **−8.3%, the best real support so far** (best in 780125 and 885233), with background as good as v6 fine-tuned. Its cost is the activity prior on activity-free dendrites: GFP bias +0.090 (v6r pretrained +0.020, v6 fine-tuned +0.033, v4 fine-tuned +0.19). **Choice:** v6s fine-tuned for the best baseline under activity, v6r pretrained where activity-free pixels matter more; both are in the viewer.
- **Reach 14 (v6f) costs about half a point** (−7.3% against −7.9%) for 1.7× faster inference (780125 trials: 107 and 98 s against 185 and 168 s on the RTX 4060 Ti), and has the smallest GFP bias. Its fine-tuning never beat step 0.

## Inference time against GIAnT main (2026-11-16)

**GIAnT main** (4cef08c) SILo on 780125, 15 trials × 2 paths, on a 16-core Threadripper PRO 5955WX with 12 workers: **2571 s** (43 min) in all. Per path: localization 410 and 296 s (loading each trial's 80 Hz movie and `localizeSources_vIM`, 12 trials at a time), alignment and source selection 19 and 27 s, extraction 748 and 993 s.

One trial's `localizeSources_vIM` (export of 780125 trial 2, 2254 frames, 36k valid pixels): 63 s on one thread (as on a SILo worker), of which **the moving median the network would replace is 20 s**; 27 s and 1.6 s on 16 threads. 878030 trial 2 (1493 frames, 18k pixels): 32 s and 11 s on one thread.

**The network** on the same five viewer trials (780125, 803121, 847983, 878030, 885233), seconds per trial in the network (A10G on Code Ocean; stats and reading excluded):

| | 780125 | 803121 | 847983 | 878030 | 885233 |
|---|---|---|---|---|---|
| v6 box, before (bf16 autocast, 512-frame tiles on a grid) | 185 | 191 | 135 | 70 | 75 |
| same precision and tiles, new code (greedy tiles, no padded copies) | 146 | 145 | 90 | 57 | 64 |
| **new default: fp16 model, whole-trial tiles** | **109** | **112** | **71** | **45** | **48** |
| new default + `torch.compile` (first trial includes compiling) | 163 | 91 | 55 | 40 | 42 |
| v6r pretrained, new default | 113 | 112 | 72 | 44 | 48 |
| **v6f (reach 14), new default** | **68** | **81** | **46** | **32** | **35** |
| v5b slab, before | 108 | 119 | 83 | 43 | 45 |
| v5b slab, new default | 55 | 73 | 41 | 28 | 29 |

On the local RTX 4060 Ti (8 GB; tiles of at most ~700 frames fit) a 780125 trial takes 184 s with the new code, and the registered-movie path (`predict-registered`) adds 8 s to load the TIFF and 10 s for stats. On the CPU (16 threads of the Threadripper, fp32) the box model needs about 1.8 µs per window voxel, 20–30× the GPU's: close to an hour per 780125 trial, so the network needs a GPU.

What made it faster:
- **Precision.** The ReZero scale is a float32 parameter, so under bf16 autocast the residual stream became float32 after the first block, and some convolutions ran as TF32. Casting the whole model to fp16 is 1.4× faster than bf16 autocast and 10× closer to fp32 (99th-percentile relative difference 3e-4 against 3e-3).
- **Tiles.** The model reaches 23 px and 263 frames beyond each output, and the imaged pixels are thin dendrites (6–20% of the frame), so 512-frame tiles on a 48-px grid processed 24–45× more voxels than they output. Whole-trial tiles halve that (13–26×), and placing tiles greedily (bands from the first uncovered valid row, tiles from the first uncovered column) removes another 10–25%. Smaller tiles are worse: the margin dominates.
- **Memory**, so whole trials fit: half-plane rotations one at a time in inference, branch outputs cropped as soon as they are done, in-place residual adds, and convolution padding instead of padded copies.
- The precision and tile changes move the old checkpoints' outputs by up to a few percent at some pixels (99th percentile 2–5% in 780125, 803121 and 878030, 0.2% in 847983 and 885233), because their variance-factor input and the box model's pooled features depend on where the window sits. Retrained checkpoints keep only the pooled features' dependence.

**Per session**, 780125's 30 trial-paths would take about 55 min in the network on one A10G with v6 (45 min compiled), or about 34 min with the reach-14 v6f, against 43 min for all of SILo; the moving median it replaces costs about 10 min of one core per session. Remaining levers:
- **Smaller spatial reach:** reach 14 instead of 23 (all spatial dilations 1): 1.4–1.6× faster per trial on the A10G (1.7× on the RTX 4060 Ti) for half a point of real support MSE, and the same localization on the simulations (v6f, above). Spatial context explained little of the baseline (R² 0.003), and the pooled same-frame features keep the field-wide information at no cost.
- **The box model's half-plane branches cost as much as both causal branches:** a slab model is 1.9× faster per voxel, but loses the same-frame tracking.
- **`torch.compile`** fuses the elementwise work (the model is memory-bound): 1.2× on Linux, plus a compile per trial length.
- **Several GPUs:** trials are independent.

## Network baselines in SiLo's localization (2026-11-16)

**Harness** (`tools/localization_eval/locnet_*`): `localizeSources_ext.m` is GIAnT main's `localizeSources_vIM` with an optional external baseline, which replaces the 4 s moving median in the high-pass and in the variance model (Vk and Vb fitted as in main). `locnet_run.m` localizes one trial with several baselines and sweeps the peak threshold on the summary image; `locnet_score.py` matches the sources to reference sources at 2 px. On real trials the harness's moving median and the Python copy of SiLo's baseline (`silo`) find exactly the same sources.

**Simulations with known sources.** `locnet_sims.py` simulates one trial from each sensor session's viewer trial (the default simulator, and the one with fast brightness changes), so the true sources are the template's 152 GIAnT sources (106, 16, 5, 25) and the true baseline is known. Single-trial localization, sums over the four sessions:

| baseline | default threshold (8): precision / recall / F1, fast-brightness sims | same, default sims | best single threshold: F1 (threshold), fast | same, default |
|---|---|---|---|---|
| moving median (main) | 0.96 / 0.53 / **0.68** | 0.94 / 0.57 / **0.71** | 0.79 (4) | 0.78 (4) |
| v6 fine-tuned | 0.84 / 0.78 / **0.81** | 0.90 / 0.78 / **0.83** | 0.83 (6) | 0.84 (7) |
| true baseline | 0.71 / 0.93 / 0.81 | 0.79 / 0.95 / 0.87 | 0.87 (15) | 0.88 (15) |
| v6s fine-tuned | 0.85 / 0.82 / 0.84 | 0.87 / 0.80 / 0.83 | 0.84 (8) | 0.84 (7) |
| v6r pretrained | 0.82 / 0.81 / 0.81 | 0.87 / 0.78 / 0.82 | 0.82 (6) | 0.82 (8) |
| v6f (reach 14) | 0.80 / 0.76 / 0.78 | 0.88 / 0.78 / 0.83 | 0.82 (6) | 0.86 (7) |
| min(v6 fine-tuned, moving median) | 0.92 / 0.68 / 0.79 | 0.93 / 0.66 / 0.77 | 0.81 (5) | 0.80 (4) |

- **At SiLo's threshold the network baseline finds half again as many true sources** (recall 0.53 → 0.78) for a small loss of precision. The moving median sits high at event pixels (+42% at source peaks), which shrinks every event's Z-score; the true baseline shows how much there is to gain.
- **With each baseline's best threshold** (one threshold for all trials; thresholds 2.5–20 swept), the network still beats the moving median (0.83–0.84 against 0.78–0.79) and closes about half of the gap to the true baseline. The best threshold moves (moving median 4, network 6–7, truth 15), so part of the gain at the default threshold is calibration.
- **Per session:** the gain is in 780125 (F1 0.68 → 0.86 at the default threshold) and 803121 (0.30 → 0.52–0.58); the 5-source 878030 and 885233 are about even (one session up, one down).
- **The networks localize alike:** v6 fine-tuned, v6s, v6r and the reach-14 v6f all reach 0.82–0.86 at their best threshold (v6s is best at the default threshold, 0.83–0.84); the differences between them are within what eight trials can resolve.
- Single trials, so SiLo's averaging of activity images over trials is not in this test; the network was trained on simulations of the same kind (the fast-brightness ones are its own pretraining distribution).

**Real trials** (one viewer trial per session), against the session's final GIAnT sources (from all trials, localized with the moving median, so this reference favors it):

| session (final sources) | moving median: found, F1 at 8, best F1 | v5b | v6 pretrained | v6 fine-tuned |
|---|---|---|---|---|
| 780125 (106) | 52, 0.57, 0.61 | 72, 0.64, 0.65 | 78, 0.62, 0.65 | 91, 0.63, 0.65 |
| 803121 (16) | 13, 0.48, 0.55 | 21, 0.38, 0.48 | 22, 0.37, 0.46 | 23, 0.46, 0.49 |
| 878030 (5) | 3, 0.25, 0.50 | 8, 0.62, 0.62 | 11, 0.50, 0.60 | 14, 0.53, 0.60 |
| 885233 (25) | 14, 0.51, 0.62 | 18, 0.56, 0.63 | 21, 0.61, 0.64 | 24, 0.61, 0.62 |
| 847983, GFP (0) | 0 | 0 | 0 | 0 |

The networks find more of the final sources in three of four sessions, none in the GFP session (no false positives where there is no activity), and fewer in 803121. Pooled over the four sessions: F1 0.54 (moving median) against 0.58–0.60 (networks) at the default threshold, and 0.58 against 0.59–0.60 at each one's best threshold.

**Full SILo on 780125** with network baselines (`slap2-f0 predict-registered` for all 30 registered movies, then SILo of the GIAnT branch `localization-network-baseline` with `localizationBaselineDir`), against the main run above:

| | moving median (main) | v6 fine-tuned |
|---|---|---|
| Path 1 sources | 130 | 192: 126 of main's 130, and 66 more (median SNR 4.5) |
| Path 2 sources | 113 | 146: 77 of main's 113, and 69 more (median SNR 5.7) |
| median SNR of all sources | 5.9 / 6.9 | 4.7 / 5.4 |
| SILo time (with other jobs on the machine) | 2571 s | 3597 s |
| v6r pretrained, same test | | Path 1: 198 (125 of 130, 73 more); Path 2: 150 (77 of 113, 73 more); the same 36 dark-pixel sources not found (artifacts, see below) |

- **More sources, as in the simulations:** 135 sources main did not find, with lower but useful SNR (4.5–5.7); main's sources that both runs found keep 91–97% of their SNR.
- **36 of main's Path 2 sources are not found.** By GIAnT's SNR they looked like good ones (median 7.7, higher than main's average), but they are not synapses (see the next section; this bullet and the next record how it looked before that test). They sit on nearly dark pixels: the movie is exactly 0 in 45–82% of frames, the mean is 1–6 counts, and events reach 30–60 counts. The moving median there is about 0, so every event stands out; the network's baseline equals the pixel's mean, events included (1.00× the mean, against 0.91× at kept sources). Such event-dominated pixels are rare in training (GIAnT's activity is more than half the mean on 0.2–2.7% of footprint pixels). The baseline is also the mean image times a correction soft-capped at a factor of 0.5–2 (`max_log_correction` 0.7), so v6d retrained with the cap at 3 (a factor of 0.05–20): it scores like v6r on windows, and **its baseline at the lost sources is still 0.99× the mean** (kept sources: 0.91×). The cap was not what held it back; the network has not learned what such pixels look like. **v6k** therefore simulates them: `--dark_frac 0,0.3` scales the baseline of up to 30% of the footprint pixels (in patches of 2–6 px) by 0.02–0.3 while their activity stays, and `evaluate --kinds dark` scores fast simulations with 30% of the support dark.
- **v6k did not fix it, and shows why.** Warm-started from v6r pretrained, 2500 steps with dark sources never beat step 0 on the selection metric (fast simulations), in either stage, so its best checkpoints are v6r pretrained. Its last checkpoint (step 2500) moves the baseline at the lost sources only from 1.00× to 0.97× the mean (kept sources 0.88× → 0.83×). The reason is in the dark simulations: **v6r already handles them**, support MSE against the mean image −61, −78, −54, −56% (dark simulations of the four sensor sessions' viewer trials, 8 windows each), against −61, −88, −61, −72% for the true baseline (v6k last: −64, −82, −59, −57%, with background in 878030 worse than the mean image, +24%). The real lost sources are a different case. The simulated dark pixels sit inside bright footprints, but the real ones are isolated: in an 11×11 neighborhood none of their pixels is in the brightest quarter (kept sources: 55%), the neighborhood's median mean is 3.1 counts (all valid pixels 4.2), and the pixel's median is 0 (events are its whole mean). To the network such a pixel looks like dim background, where the baseline is the mean. (The planned next test, simulating sources on dim background, is moot: these are not sources.)
- The extra time is mostly extraction of the extra sources (and other jobs running at the same time); reading the baseline files costs a few seconds per trial.
- **Diagnostic: the smaller of the two baselines** (`localizationBaselineCombine = 'min'`, same network baselines). Path 1: 154 sources, 125 of main's 130 and 29 more; Path 2: 125, 106 of main's 113 (32 of the 36 dark-pixel sources come back) and 19 more; matched sources keep their SNR. It adds fewer sources than the network alone, because the moving median's low bias on dim background raises the spread of the summary image, and the peak threshold is relative to that spread. On the simulations it lands between the two (best single-threshold F1 0.81 / 0.80). Since the 32 sources it brings back are artifacts (next section), combining baselines this way only adds false sources.

## Are the lost sources synapses? (2026-11-17)

Earlier GIAnT versions made artifacts in dim areas of the activity image (lines along the scan, series of fine dots), so the 36 Path 2 sources the network runs do not find were tested on the movies themselves (`tools/localization_eval/source_patches.py`, `source_flash_check.py`):

- **Patches:** 17×17 px around every source of main and every network-only source, all 15 trials of the registered 80 Hz movies, plus **control pixels** more than 6 px from any source and matched to the lost sources' brightness, share of zero frames and distance to the ROI edge.
- **Flash:** the 30 largest 3-frame events of the centre 3×3, their mean image (minus frames t−25..t−10) with a 2-D Gaussian fit, and the event-triggered centre trace.
- **The selection-free test.** Picking any pixel's largest frames makes a "flash" at that pixel (centre z ≈ 31–35 for every category, control pixels included). So the signal is measured only outside the window used to pick the events: in a ring 3–4 px out in the same frames (a synapse-sized disk reaches it) and in the decay tail t+3..t+8 (the sensor's decay), each as a z-score against the same statistic at random times. A source passes with both above 3.

Path 2:

| | n | flash sigma, major / minor (px) | kinetics FWHM (frames) | zero frames | ring z | tail z | **pass** |
|---|---|---|---|---|---|---|---|
| found by both runs | 77 | 1.92 / 1.56 | 4 | 0.00 | 16.8 | 9.0 | **75 (97%)** |
| only main (moving median) | 36 | 1.05 / 0.84 | 3 | 0.61 | 0.4 | 0.6 | **0** |
| only the network (v6 fine-tuned) | 69 | 2.01 / 1.55 | 4 | 0.00 | 15.1 | 6.7 | **66 (96%)** |
| control pixels | 36 | 1.09 / 0.93 | 3 | 0.53 | 0.9 | 0.4 | 1 (3%) |

- **The lost sources are noise picked at single pixels.** Their flashes are one pixel and three frames (the size of the picking window), with no ring and no decay, exactly like the control pixels; none of the 36 is a disk with a tail. They are not tied to motion (registration shift at their events at the 47th percentile of all frames), and around several of them main's activity image shows horizontal streaks rather than a blob.
- **GIAnT's own event times agree.** At the 30 largest GIAnT events of each source (activity channel), the decay tail is z 0.8 for the lost sources (3% above 3) against 7.7 for kept ones (91%). Their ring signal (z 3.9) is what picking on GIAnT's footprint makes (13% of its mass lies in the ring), and control pixels at the same times show nothing (z −0.3), so the events are local, not frame-wide.
- **Where they come from:** 14% of Path 2's imaged pixels are exactly 0 in more than half the frames. Such pixels are 26% of those within 2 px of an ROI edge, 56% of the two small ROIs (under 2000 px) and 6% of the interior. The lost sources sit there (median 4.7 px from the edge against 11.7 px for kept sources; a third in the small ROIs, against 1%). On such pixels the moving median of the 8-frame-smoothed movie is half the mean (0.51× within 2 px of the edge, 0.87× in the interior), so photon noise stands out. The network's baseline there is the mean, which is right.
- **Path 1** has fewer zero-dominated pixels (10%, no small ROIs). All 126 sources found by both runs pass, 62 of the 66 network-only ones pass, and 1 of 20 control pixels. Main's 4 Path 1 sources without a match pass too, but each has a network source 1.4–1.7 px away and a second main source 1.8–2.1 px away; they are casualties of the one-to-one matching at 1.5 px, not losses.

**On 780125 the network baseline finds every validated source and adds very few false ones:**

| | Path 1: sources, passing | Path 2: sources, passing |
|---|---|---|
| moving median (main) | 130, 130 (100%) | 113, 75 (66%) |
| v6 fine-tuned | 192, 188 (98%) | 146, 141 (97%) |

The network adds 128 validated sources (62 + 66), loses none, and removes 36 false ones. The real-trial table above scored against the final moving-median sources, which include these false ones, so it favors the moving median.

**Viewer:** `tools/localization_eval/activity_viewer.py` writes one self-contained HTML file (`C:\GIAnT_testdata\bench_f0net\source_check\activity_viewer_780125.html`, 9 MB). It shows two panels side by side: any run's activity image (all trials or one trial) or the mean image, with synchronized zoom and pan, contrast and gamma, and hold-to-flicker. Sources are marked by which run has them, dashed where they fail the flash test. Clicking a source shows its flash image, kinetics and test values, and a sortable table lists them all. It covers four runs: main, v6 fine-tuned, v6r pretrained, and the min combination.

**Decisions:**
- **No more dark-source simulation.** v6k's direction is closed (`--dark_frac` stays as an option); the network's mean-level baseline on zero-dominated pixels is correct.
- **The simulator's low counts should match the real data.** Real movies are never negative, and dim pixels are exactly 0 in many frames (37% at 0.5–2 counts, 27% at 2–4, 9% at 4–8), most of all at ROI edges and in small ROIs. The simulated movies are negative in 6.7% of values and never exactly 0. That is why the localization simulations gave the moving median a precision of 0.94–0.96 while on real Path 2 it is 0.66: they lack its main false-positive mode. Next simulator change: non-negative photon-count noise with the measured zero fractions, plus zero-dominated ROI edges and small ROIs. Check first that the moving median then makes edge false positives in the localization simulations, then retrain on it.
- **Real-data localization is scored with the flash test from now on** (precision = share of a run's sources that pass; recall against the union of passing sources), not against one run's final sources.
- **For GIAnT:** with network baselines these false sources disappear. If the moving median stays as an option, SiLo needs a guard at zero-dominated pixels: the flash test as a source-selection check, or a noise model that does not take the median there.

## Realistic low counts, flips, and activity in the baseline (2026-11-17)

**Realistic low counts** (`SimConfig.photon_zeros`, `train --photon_zeros`). Real movies are photon counts: never negative, and dim pixels are exactly 0 in many frames. The simulated movies were negative in 7.7% of voxels and never exactly 0. On pixels where zeros are likely, the simulator now maps its noise, voxel by voxel, onto a zero-inflated distribution with the same mean and variance: 0, or else lognormal. It uses a Gaussian copula through a correlated field with the template's noise kernels, so the noise keeps its structure in time and space. The share of zeros is exp(−mean/c), with c the template pixel's mean count per photon event, taken from its measured share of zero frames (stats v5: `zero_movie`). So ROI edges and small ROIs come out as zero-dominated as in the template. 780125 (Path 1 viewer trial):

| | negative voxels | zero frames at 0.5–2 / 2–4 / 4–8 counts | moving median of 8-frame means / mean: within 2 px of the edge, 2–4 px, interior |
|---|---|---|---|
| real | 0 | 0.42 / 0.31 / 0.11 | 0.66 / 0.73 / 0.92 |
| simulated, old noise | 7.7% | 0 / 0 / 0 | 0.59 / 0.63 / 0.89 |
| simulated, photon_zeros | 0.1% (bright pixels, unchanged) | 0.45 / 0.31 / 0.11 | 0.74 / 0.75 / 0.89 |

The old noise already pulled the moving median of dim pixels below the mean, as much as the real data do. So the moving median's false sources on real Path 2 come mostly from the template geometry, the zero-dominated small ROIs that only Path 2 has. The localization simulations so far used Path 1 templates only.

**Augmentation.** Training windows were flipped at random along rows and columns (no rotations). Flips are now up/down only by default (`--flip rows`; rows are the DMD's short axis), because the microscope scans and only that flip leaves the image alike. The box model's half-plane branch, though, ran one trunk over all four 90° rotations of the window, which assumed the image looks the same rotated. It now has one trunk per direction (`ModelConfig.hp_shared` False). A shared v6 trunk warm-starts all four, so the start is unchanged (tested).

**Activity in the baseline.** Measured three ways (`tools/leak_check.py`; `evaluate` now reports `sup_leak_*`):

- **Simulations, against the true baseline:** the slope of (baseline − truth) on the activity at support pixels, 8-frame means. All v6 models follow the activity: v6 fine-tuned 0.14–0.27, v6r pretrained 0.10–0.24, v6s fine-tuned 0.10–0.22, v6f 0.09–0.24 (8 simulated trials, 4 sessions). v6r pretrained never saw real data, so the leak is not only learned in real fine-tuning.
- **Real trials, slope** of the baseline's fast part (8-frame mean minus its 4 s running mean) on the activity's fast part at support pixels: v6 models 0.026–0.036 (780125), 0.051–0.098 (803121), 0.037–0.047 (885233); the slab models v4 and v5b −0.016 to +0.017; SiLo's moving median about 0. Fine-tuning does not change it (v6r 0.031 → 0.032, 0.072 → 0.076).
- **Real trials, during the strongest population responses** (the 10% of frames with the largest summed activity, against the quieter half), rise of the fast part in % of the mean:

| session | movie at background pixels | movie − activity at support | v6 baselines at support | v6 baselines at background | v5b at support | SiLo at support |
|---|---|---|---|---|---|---|
| 780125 | +1.5% (SE 0.4) | +0.9% | +2.0 to +3.2% | +1.6 to +2.1% | 0.0% | −0.1% |
| 803121 | +5.2% (SE 0.9) | +2.6% | +2.3 to +2.5% | +1.8 to +2.0% | +0.1% | −0.1% |
| 885233 | +5.2% (SE 0.8) | +4.7% | +3.5 to +3.7% | +3.5 to +3.8% | +0.5% | −0.3% |
| 878030 | −0.3% (SE 0.8) | +9.0% | +2.1 to +2.6% | −0.1 to +0.2% | −0.1% | −0.4% |

- **Background pixels brighten with the responses**, by up to 5%: a real shared brightening (neuropil glutamate or stimulus light). The box models follow it at background pixels, partly; the slab models and the moving median don't.
- **At synapses the v6 baselines rise 2–4% during strong responses.** In 803121 and 885233 that is no more than the shared brightening. In 780125 and 878030 it is 1–2.5 points more: a small leak of the synapses' own activity, which matches what the viewer shows during stimuli.
- **Mechanism:** the box model watches the same frame outside its blind box (half-planes and pooled features) to track fast shared brightness, and many synapses responding together look like a frame-wide brightening. The slab models can't see the same frame and don't leak.
- **The stimulus rhythm (2 s at 2 Hz, then 1 s off) is used too, but it is the smaller part.** Simulations whose activity timeline is cut at quiet frames and reordered (`SimConfig.shuffle_prob`; `locnet_sims.py` kind "simshuf"; events stay whole, the rest of the simulation is the same) against the same simulations in the original order, leak against the true baseline:

| | v6r pretrained | v6r fine-tuned | v6s pretrained | v6s fine-tuned |
|---|---|---|---|---|
| 780125, rhythm kept / shuffled | 0.159 / 0.148 | 0.179 / 0.169 | 0.096 / 0.082 | 0.140 / 0.129 |
| 803121 (clearest rhythm: summed activity correlates +0.28 at 1.5 s, +0.19 at 3 s) | 0.142 / 0.114 | 0.195 / 0.172 | 0.067 / 0.046 | 0.102 / 0.083 |
| 885233 | 0.242 / 0.226 | 0.267 / 0.252 | 0.187 / 0.161 | 0.223 / 0.199 |
| 878030 (5 sources, no clear rhythm) | 0.100 / 0.124 | 0.148 / 0.173 | 0.118 / 0.124 | 0.170 / 0.188 |

  The rhythm accounts for 0.01 (780125) to 0.02–0.03 (803121, 885233) of the leak; most of it remains without any rhythm. In 878030, with 5 sources and no clear rhythm, shuffling makes no consistent difference (the leak there rests on few events).
- **Real fine-tuning adds leak**: +0.02 to +0.05 against the true baseline in every session (v6r and v6s pretrained → fine-tuned). Its target, movie − activity, still holds the part of the events GIAnT did not fit, which the context makes predictable. The checkpoint with the least leak is v6s pretrained (simulations only, from scratch).

**Guards against the leak** (options, used in v7): `--sim_event_weight` weights simulated voxels during events (activity above half the photon-noise SD, ±8 frames) more, so following the activity costs more where the truth is known. `--event_mask` drops real training voxels during GIAnT events, where the target still holds the part of the events GIAnT did not fit. `--shuffle_prob` breaks the stimulus rhythm in a share of simulated trials.

**Shuffling and the baseline.** Shuffling reorders only the activity: the true baseline of a shuffled simulation is bit-for-bit that of the same simulation in order (bleaching, slow and fast shared brightness and the slow excess stay continuous), and the v6 models track it as well (error against the truth within 1–4 points of the ordered simulations, 4 sessions × 4 checkpoints). But the activity is never zero, even at the quiet frames where it is cut, so every cut is a step in the activity pattern. The summed change of the support pixels' activity at a cut is 3.4× the usual frame-to-frame change (50 cuts in a 780125 trial, 2% of frames, carry 7.5% of all activity change). A network trained on that may learn that abrupt, lasting steps are activity, and real baselines do step (motion, fast shared brightness). And it buys little: the rhythm explains 0.01–0.03 of a 0.1–0.25 leak. So v7c is v7 without shuffling: v7 against v7c shows what training on shuffled timing costs or gains, v7c against v7b what the other two guards do. Unless v7 clearly beats v7c, shuffling stays a diagnostic.

## Bias at trial edges (2026-11-17)

**Method: cut trials into pieces** (`tools/edge_pieces.py`). Neither GIAnT's activity nor a residual against the movie is a sound reference near trial edges: the activity was fitted with GIAnT's own baseline, which may be biased there too, and the residual assumes activity does not change near edges. So each trial is predicted whole and again cut into 512-frame pieces, each piece predicted as a trial of its own but with the whole trial's mean image, variance maps and gain, so only the truncation in time differs. At a cut the pieces sit at a trial edge while the whole trial's prediction is in its middle: (piece − whole) / whole, by distance from the cut, is the edge bias alone, on real data as on simulated, and each cut adds two edges. It is 0 beyond the model's temporal reach (263 frames), as it must be (|piece − whole| ≤ 0.2% at 256–400 frames). On simulated trials the pieces and the whole trial are also compared with the true baseline.

**Simulations** (8 trials: the 4 sessions' viewer trials as templates, default and fast-brightness simulations; 2–3 cuts each), piece − whole in % of the baseline (± SE over trials):

| | 0–8 frames | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| v6r pretrained, support, end of a piece | +4.1 ± 1.2 | +2.5 ± 0.9 | +0.9 ± 0.5 | +0.7 ± 0.2 | +0.5 ± 0.1 | +0.2 |
| v6r pretrained, support, start of a piece | +1.8 ± 0.5 | +0.1 | +0.1 | +0.5 | +0.2 | +0.1 |
| v6r pretrained, background, end | +2.2 ± 0.3 | +1.5 | +1.2 | +1.0 | +0.6 | +0.2 |
| v6r pretrained, background, start | +1.5 ± 0.2 | +0.3 | +0.3 | +0.5 | +0.3 | +0.2 |
| v6s fine-tuned, support, end | +0.1 | −0.6 | −0.6 | −0.1 | +0.1 | +0.1 |
| v6s fine-tuned, support, start | +2.9 ± 0.8 | +2.9 ± 0.6 | +2.2 ± 0.5 | +1.3 ± 0.3 | +0.4 | 0.0 |
| v6s fine-tuned, background, end | +0.4 | −0.5 | −0.2 | +0.3 | +0.3 | +0.1 |
| v6s fine-tuned, background, start | +1.2 ± 0.3 | +1.2 | +1.0 | +0.7 | +0.3 | +0.1 |

Against the true baseline the pieces agree: at support pixels v6r is 5.1 points above its mid-trial bias in the last 8 frames before a cut, v6s 4.4 points above in the first 8 after one. **Both checkpoints put the baseline too high at trial edges, each mostly at one edge (v6r at the end, v6s at the start), by 2–4% of the baseline at footprint pixels in the first or last 0.1–0.2 s and ~1% out to 0.4–0.8 s.** A too-high baseline at the edges shrinks events there (SiLo's Z-scores, extracted amplitudes).

**Real trials** (the five sessions' viewer trials, 2–3 cuts each; footprint support from the export, which only labels pixels), piece − whole in % of the baseline (± SE over trials):

| | 0–8 frames | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| v6r pretrained, support, end of a piece | +5.2 ± 2.2 | +3.9 ± 2.0 | +1.9 ± 1.3 | +1.3 ± 0.7 | +0.7 ± 0.2 | +0.1 |
| v6r pretrained, background, end | +2.3 ± 0.6 | +1.8 ± 0.5 | +1.4 ± 0.3 | +1.2 ± 0.2 | +0.7 ± 0.1 | +0.2 |
| v6r pretrained, support / background, start | +1.6 / +1.1 | 0.0 / +0.2 | −0.1 / +0.2 | +0.4 / +0.4 | +0.2 / +0.3 | +0.1 |
| v6s fine-tuned, support, start of a piece | +2.9 ± 1.1 | +2.8 ± 0.9 | +2.2 ± 0.7 | +1.1 ± 0.3 | +0.3 ± 0.1 | +0.1 |
| v6s fine-tuned, background, start | +1.0 ± 0.4 | +1.1 ± 0.4 | +0.9 ± 0.3 | +0.6 ± 0.1 | +0.2 | 0.0 |
| v6s fine-tuned, support / background, end | +0.1 / +0.7 | −0.7 / −0.3 | −0.5 / 0.0 | 0.0 / +0.4 | +0.1 / +0.3 | +0.1 |

The same pattern and size as in the simulations, so the simulations' edge bias is what real trials get. It is largest in the dim 878030 (v6r, all pixels: +5.9% in the last 8 frames) and small, slightly negative, in the GFP control. (The earlier estimates from residuals against GIAnT's activity, or against the movie averaged over trials, are superseded: they depended on GIAnT's own baseline or assumed steady activity near edges.)

**Why, and the fix:** uniformly placed training windows put only ~7% of their outputs in the first or last 64 frames of a trial. `--edge_frac` makes that share of windows start or end their loss region at a trial edge (±64 frames). The v7 runs do not use it; the next run should, judged with `edge_pieces.py` on simulated (against the truth) and real trials.

## Machines without a GPU (2026-11-17)

**CPU inference is not an option.** Forward time per output voxel on the 16-core Threadripper (fp32, all threads) against the local RTX 4060 Ti (fp16), same tiles (128 output frames × 48² px):

| variant | parameters | CPU cost relative to v6 | CPU / GPU |
|---|---|---|---|
| v6 box | 310k | 1 | 24× |
| v6f (reach 14) | 310k | 0.68 | 25× |
| slab (no box, as v5) | 188k | 0.76 | 26× |
| box, width 16 / 12 | 78k | 0.51 | 25× |
| box, width 8 / 8 | 26k | 0.24 | 19× |
| slab, width 16 | 48k | 0.34 | 23× |

A v6 780125 trial-path takes 184 s on the RTX 4060 Ti, so about 74 min on the CPU: ~37 h for a 30-trial-path session, against 43 min for all of SILo. The smallest variant (untrained here, and certain to lose accuracy) would still need ~9 h per session. Conv3d on CPU already runs through oneDNN, and this Zen 3 CPU has no bf16 units, so runtimes such as ONNX Runtime would not close a 20× gap.

**Recommendation: make a modest NVIDIA GPU mandatory for the network baseline, and keep the moving median as an explicit option, never a silent fallback.**
- **Hardware:** any CUDA GPU supported by current PyTorch builds, 8 GB recommended. `predict` sizes its tiles to the free memory, so 4–6 GB cards work with shorter tiles, more slowly. A 780125 trial-path: 184 s on an RTX 4060 Ti 8 GB (~1.5 h per session with v6, ~55 min with the reach-14 v6f), 109 s / 68 s on an A10G. Trials are independent, so several GPUs scale linearly.
- **GIAnT:** a parameter `localizationBaseline` = 'network' (default once validated) or 'movmedian'. With 'network', GIAnT runs `slap2-f0 predict-registered` (a configured Python environment and checkpoint) for trials without a baseline file, after motion correction and before localization. Without a usable GPU it stops with a clear message: run on a GPU machine, compute the baseline files elsewhere, or choose 'movmedian'. The current branch already fails loudly when a baseline file is missing, rather than falling back. The baseline used (and the checkpoint) should be written into the outputs, so results stay traceable.
- **CPU-only users** get the baseline files from a GPU elsewhere (the Code Ocean GPU capsule, a cluster GPU node, a lab workstation): `predict-registered` needs only the motion-correction folder and writes one small HDF5 file per trial. Or they choose 'movmedian' knowingly. On Path 2 of 780125 a third of the moving median's sources failed the flash test, and it finds fewer real sources.
- **A CPU-friendly distilled model** is possible (width 8 is ~4× cheaper) but would still be hours per session and less accurate. Not worth it unless many users lack GPUs.
- Apple Silicon (PyTorch MPS) and AMD (ROCm) are untested.

## v7: guards against the leak (2026-11-18)

**Runs.** All three start from v6r pretrained and train 3000 steps on simulations, then fine-tune 1700 steps on real and simulated windows, with realistic low counts (`--photon_zeros`), up/down flips and per-direction half-plane trunks:

- **v7b:** no guards.
- **v7c:** `--sim_event_weight 4` throughout, and `--event_mask 0.5` in fine-tuning.
- **v7:** v7c plus `--shuffle_prob 0.5`.

**No guarded checkpoint beat its start.** Checkpoint selection (fast-brightness simulations in pretraining, real plus activity-free data in fine-tuning) kept step 0 in both stages of v7 and v7c, so their best checkpoints are v6r's own weights. v7b pretraining ended slightly better than v6r (best at step 2000); its fine-tuning did not, so its best checkpoint is step 0.

Validation over training, averaged over the six checkpoints after step 0. Leak is the slope at support pixels; bias is truth − baseline in units of the trial's median pixel brightness, so positive means too low:

| | leak, fast-brightness sims | bias, fast-brightness sims, support | bias, activity-free sims, support | leak, real windows |
|---|---|---|---|---|
| start (v6r pretrained) | 0.098 | −0.052 | +0.052 | 0.040 |
| v7b pretraining | 0.079 | +0.041 | +0.091 | 0.023 |
| v7c pretraining | 0.072 | +0.136 | +0.150 | 0.017 |
| v7 pretraining | 0.070 | +0.143 | +0.150 | 0.016 |
| v7b fine-tuning (from v7b at 0.094 / −0.015 / +0.065 / 0.038) | 0.106 | +0.001 | +0.090 | 0.051 |
| v7c fine-tuning (from v6r) | 0.080 | +0.047 | +0.111 | 0.018 |
| v7 fine-tuning (from v6r) | 0.081 | +0.047 | +0.111 | 0.019 |

- **Shuffling does nothing.** v7 and v7c agree at every step within noise. In the full evaluation the v6r leak is 0.136 on rhythmic and 0.131 on shuffled fast-brightness simulations. Shuffling stays a diagnostic.
- **Event weighting trades leak for a baseline that is too low everywhere**, including where there is no activity at all. In pretraining it lowers the leak by 0.007 and lowers the baseline by 0.06 in activity-free simulations and by 0.10 at activity.
- **Why, by construction:** given what the network sees, a frame-wide brightening can be either activity or a baseline change. The unweighted loss is minimized by the conditional mean, which is unbiased. Weighting event voxels w× is the same as telling the network that events are w× more likely than the simulator makes them: it moves the optimum toward "it was activity" and lowers the baseline wherever the brightening is ambiguous. A scalar toy (brightness = baseline + event + noise, events in 20% of frames) gives: weight 1, bias 0 and leak slope 0.36; weight 4, bias +0.20 overall (+0.33 on frames without an event) and leak slope 0.33. So the leak of the unweighted fit is not a training failure the loss can fix. Lowering it honestly needs more information in the inputs, or simulated activity and shared brightening whose statistics match the real data.
- **Masking GIAnT's events in real fine-tuning is the useful part.** It removes targets that still hold unfitted activity rather than reweighting correct ones. Fine-tuning without guards raises the real-window leak (v7b 0.038 → 0.051, as in v6). With the guards it stays near 0.018, at a smaller bias cost than event weighting has in pretraining. The runs did not separate the event mask from the event weight in fine-tuning.

**Full evaluation, v7b pretrained against v6r pretrained** (means over sessions):

- **Simulations:** v7b is better on fast-brightness simulations. Its support error is 8.6% above the oracle's, against 17.6% for v6r, and 68.2% below the mean image's, against 65.8%. Leak is 0.129 against 0.136.
- **Real support pixels:** about the same, −8.1% against −7.9% relative to the mean image.
- **Real background:** slightly worse, +0.5% against +0.3%, and its bias doubles (+0.024 against +0.010).

**Real trials** (`leak_check --real`, the viewer trials): slope of the baseline's fast part on the activity at support pixels.

| | 780125 | 803121 | 878030 | 885233 |
|---|---|---|---|---|
| v6r pretrained | 0.031 | 0.072 | 0.002 | 0.043 |
| v7 at the end of pretraining | 0.030 | 0.055 | 0.012 | 0.035 |
| v7 at the end of fine-tuning | 0.023 | 0.056 | 0.004 | 0.030 |
| v7b pretrained | 0.034 | 0.063 | 0.015 | 0.044 |
| v7b at the end of fine-tuning | 0.032 | 0.062 | 0.027 | 0.042 |

The guarded checkpoints follow the activity 20–30% less in 780125, 803121 and 885233. 878030 has 5 sources and is noise. During strong population responses the guarded fine-tuned baseline at support pixels rises 1.7–3.0%, against 2.1–3.5% for v6r.

**Decisions.**

- Drop `--sim_event_weight`, and keep shuffling as a diagnostic.
- Keep v6r pretrained as the default checkpoint: v7b is no clear improvement.
- **v8** adds `--edge_frac 0.25` to v7b's pretraining, and `--event_mask 0.5` with `--edge_frac 0.25` in fine-tuning. Judge it on leak and bias in the simulations, on the real-trial leak, and on the edge bias with `edge_pieces.py`.
- Whether the baseline should follow the stimulus-locked shared brightening is a question about the simulator's shared-brightness statistics (`--fast_global_sd`, `--fast_field_sd`), not about the loss.

## v8: edge windows and the event mask alone (2026-11-18)

**Run.** v7b's recipe plus `--edge_frac 0.25` in both stages and `--event_mask 0.5` in fine-tuning: from v6r pretrained, 3000 steps on simulations and 1700 steps of fine-tuning on real and simulated windows, with realistic low counts, up/down flips and per-direction half-plane trunks, and no event weighting or shuffling. Selection kept step 2500 of pretraining and step 600 of fine-tuning, the first fine-tuning in these runs to beat its start. Validation is noisy (the selection score moves by up to 0.07 between neighbouring checkpoints), so which step won is partly luck.

**Validation over training** (means of the checkpoints after step 0, as in the v7 table):

| | leak, fast-brightness sims | bias, fast-brightness sims, support | bias, activity-free sims, support | leak, real windows |
|---|---|---|---|---|
| v7b pretraining | 0.079 | +0.041 | +0.091 | 0.023 |
| v8 pretraining | 0.080 | +0.039 | +0.092 | 0.024 |
| v7b fine-tuning | 0.106 | +0.001 | +0.090 | 0.051 |
| v8 fine-tuning | 0.089 | −0.001 | +0.068 | 0.032 |
| v7c fine-tuning (event mask and event weight) | 0.080 | +0.047 | +0.111 | 0.018 |

- The edge windows leave the mid-trial validation windows unchanged, as they should.
- **The event mask on its own** cuts fine-tuning's real-window leak from 0.051 to 0.032, and it lowers the bias on activity-free simulations rather than raising it. The event weight's further cut, to 0.018, came only with the too-low baseline.

**Full evaluation** (means over sessions; bias in units of the trial's median pixel brightness, positive = baseline too low):

| | v6r pretrained | v7b pretrained | v8 pretrained | v8 fine-tuned |
|---|---|---|---|---|
| fast-brightness sims: support error above the oracle's | +17.6% | +8.6% | **+3.6%** | +15.4% |
| fast-brightness sims: leak | 0.136 | 0.129 | **0.106** | 0.136 |
| fast-brightness sims: support bias | −0.061 | −0.043 | −0.037 | −0.085 |
| activity-free sims: support / background bias | +0.050 / +0.011 | +0.055 / +0.022 | +0.049 / +0.017 | **+0.017 / +0.001** |
| real support pixels, error vs mean image | −7.9% | −8.1% | −8.2% | −8.0% |
| real background, error vs mean image | +0.3% | +0.5% | +0.5% | **0.0%** |
| real background bias | +0.010 | +0.024 | +0.019 | **0.000** |

- **v8 pretrained is the best checkpoint so far on simulations.** Its support error is within 4% of the oracle's and it leaks least. On real data it matches v7b: support pixels like v6r, background slightly worse.
- **v8 fine-tuned is the first checkpoint that matches the mean image on real background**, and it is unbiased where there is no activity. But it raises the baseline everywhere by about 0.03. At support pixels with activity it ends up higher than v6r's (−0.085 against −0.061), and its leak is back at v6r's level.

**Real trials** (`leak_check --real`, the viewer trials): slope of the baseline's fast part on the activity at support pixels.

| | 780125 | 803121 | 878030 | 885233 |
|---|---|---|---|---|
| v6r pretrained | 0.031 | 0.072 | 0.002 | 0.043 |
| v7 at the end of fine-tuning (event weight) | 0.023 | 0.056 | 0.004 | 0.030 |
| v8 pretrained | 0.030 | 0.064 | 0.011 | 0.040 |
| v8 fine-tuned | 0.033 | 0.054 | 0.013 | 0.041 |

On real trials v8 follows the activity about as much as v6r. Only the event-weighted v7 follows it less, at the cost of the too-low baseline.

**Trial edges** (`edge_pieces.py`, the same trials and cuts as before): piece − whole, in % of the baseline, by frames from the cut. SE of the first bin: about 1–1.5 at support pixels and 0.3–0.8 in background (simulations), 1.5–2.6 and 0.5–1.1 (real trials).

| simulations | 0–8 frames | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| support, end of a piece: v6r pretrained | +4.1 | +2.5 | +0.9 | +0.7 | +0.5 | +0.2 |
| v7b pretrained | +5.0 | +3.8 | +1.9 | +1.2 | +0.5 | +0.2 |
| v8 pretrained | +4.2 | +3.3 | +1.6 | +1.0 | +0.5 | +0.3 |
| v8 fine-tuned | +2.2 | +2.5 | +1.4 | +0.9 | +0.4 | +0.2 |
| support, start of a piece: v6r / v7b / v8 pretrained / v8 fine-tuned | +1.8 / +1.8 / +1.2 / +0.3 | +0.1 / +0.6 / +0.2 / +0.4 | +0.1 / −0.1 / −0.5 / −0.2 | +0.5 / +0.1 / −0.1 / 0.0 | +0.2 / 0.0 / −0.1 / 0.0 | +0.1 / 0.0 / 0.0 / 0.0 |
| background, end: v6r pretrained | +2.2 | +1.5 | +1.2 | +1.0 | +0.6 | +0.2 |
| v7b pretrained | +2.9 | +2.4 | +1.7 | +1.3 | +0.5 | +0.2 |
| v8 pretrained | +2.0 | +2.1 | +1.5 | +1.1 | +0.5 | +0.2 |
| v8 fine-tuned | −0.7 | +0.2 | +0.3 | +0.4 | +0.4 | +0.2 |
| background, start: v6r / v8 pretrained / v8 fine-tuned | +1.5 / +1.5 / +0.8 | +0.3 / +0.3 / +0.6 | +0.3 / −0.2 / +0.1 | +0.5 / 0.0 / +0.2 | +0.3 / 0.0 / +0.1 | +0.2 / +0.1 / +0.1 |

| real trials | 0–8 frames | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| support, end of a piece: v6r pretrained | +5.2 | +3.9 | +1.9 | +1.3 | +0.7 | +0.1 |
| v8 pretrained | +5.0 | +4.3 | +2.1 | +1.4 | +0.6 | +0.1 |
| v8 fine-tuned | +2.6 | +3.1 | +1.7 | +1.2 | +0.6 | +0.1 |
| background, end: v6r pretrained | +2.3 | +1.8 | +1.4 | +1.2 | +0.7 | +0.2 |
| v8 pretrained | +2.2 | +2.5 | +1.9 | +1.3 | +0.6 | +0.2 |
| v8 fine-tuned | −0.5 | +0.5 | +0.6 | +0.6 | +0.4 | +0.2 |
| support, start: v6r / v8 pretrained / v8 fine-tuned | +1.6 / +0.8 / 0.0 | 0.0 / −0.1 / +0.2 | −0.1 / −0.6 / −0.3 | +0.4 / −0.2 / 0.0 | +0.2 / −0.2 / −0.1 | +0.1 / 0.0 / 0.0 |
| background, start: v6r / v8 pretrained / v8 fine-tuned | +1.1 / +1.2 / +0.6 | +0.2 / +0.3 / +0.6 | +0.2 / −0.2 / +0.1 | +0.4 / −0.1 / +0.2 | +0.3 / −0.1 / 0.0 | +0.1 / +0.1 / +0.1 |

- **Edge windows in pretraining help little.** Against v7b, the same run without them, the excess in the last 8 frames falls from 5.0% to 4.2% at support pixels and from 2.9% to 2.0% in background. On real trials v8 pretrained is no better than v6r.
- **v8 fine-tuning halves the excess at the end of a trial at support pixels**, and it removes it at the start and in background. What remains is +2–3% at support pixels in the last 16 frames (0.2 s), and about 1% out to 64 frames.
- Averaged over the training distribution, the conditional mean is unbiased at edges as anywhere else. A remaining edge bias therefore means one of two things: the network still falls short of the conditional mean at edges, or the test trials differ there from what it was trained on. A larger edge share or longer pretraining is cheap to try and to check with `edge_pieces.py`.

**Localization on the simulations.** Same harness and the same 8 simulated trials with known sources as the v6 table above; pooled over trials:

| baseline | default threshold (8): precision / recall / F1, fast-brightness sims | same, default sims | best single threshold: F1 (threshold), fast | same, default |
|---|---|---|---|---|
| v6r pretrained | 0.82 / 0.81 / 0.81 | 0.87 / 0.78 / 0.82 | 0.82 (6) | 0.82 (8) |
| v6s fine-tuned | 0.85 / 0.82 / 0.84 | 0.87 / 0.80 / 0.83 | 0.84 (8) | 0.84 (7) |
| v8 pretrained | 0.80 / 0.84 / 0.82 | 0.79 / 0.80 / 0.80 | 0.82 (8) | 0.80 (10) |
| v8 fine-tuned | 0.79 / 0.80 / 0.80 | 0.82 / 0.78 / 0.80 | 0.81 (7) | 0.80 (9) |

- **v8 localizes no better than v6r**, and slightly worse on the default simulations. At the default threshold, v8 pretrained finds 249 of the 304 true sources (v6r 242) but makes 63 false ones (v6r 46), most of them in the dim 878030 and 885233. The true baseline makes 95 false ones at that threshold, so more false sources at a fixed threshold partly come with a more accurate baseline. But v8 does not gain at its own best threshold either.
- The differences are within what eight trials can resolve. Still, v8's better baseline error and leak in simulations do not carry over into localization. A checkpoint should be chosen on localization as well: these simulations, and the flash test on real trials.

**Decisions.**

- Keep `--event_mask 0.5` in fine-tuning and `--edge_frac 0.25` in both stages; neither costs anything measurable. `--sim_event_weight` stays dropped.
- **Keep v6r pretrained as the default.** v8 pretrained has the more accurate, less leaky baseline in simulations, and v8 fine-tuned the unbiased background and the smaller edge bias. Neither localizes better, and on real trials both follow the activity as much as v6r does.
- The edge bias at the end of trials is the one systematic error here that training can still plausibly reduce. At source pixels it is +2–3% in the last 0.2 s with v8 fine-tuned, and +4–5% with the other checkpoints. Next, try a larger `--edge_frac`, judged with `edge_pieces.py` and the localization simulations.

## Residual motion and blur (2026-11-18)

Can the network see small, fast motion left after registration and follow it in the baseline? In principle it could: pixels 5 px or more from the predicted one are visible in the output frame, so a frame's displacement can be read from the surround within the 94 × 94 window. Nothing time-varying from beyond the window enters: the whole-trial inputs are constant. The pooled features cannot carry motion either. They are fractional deviations from the mean image, averaged over rings, and a shift brightens one edge and darkens the opposite one, which cancel.

**Simulator** (all off by default; without them the output is bit-identical to before):

- `motion_sd_px`, `motion_tau_frames`: rigid displacement d(t), one OU process per axis.
  - The baseline and the activity move (cubic-spline shift of each frame). The scan does not, so the valid pixels and the noise stay where they are.
  - `truth/baseline` is the moved baseline; `truth/baseline_static` and `truth/motion` are written too.
  - The mean image and the variance map are those of the moving trial (the static mean moved by 128 of the displacements).
  - Motion is drawn last, so the same seed without motion gives the static baseline exactly.
  - Check: moved − static baseline against −d · ∇B has slope 1.01 and correlation 0.99.
- `motion_substeps`: the motion is drawn at n steps per frame and pooled through the frame-formation kernel, as the 80 Hz frames pool 200 Hz samples. The kernel is the template's temporal noise kernel, interpolated to the steps.
  - Each frame sees the kernel-weighted mean displacement. It is blurred by the displacements' spread within the kernel, applied to second order: ½ c_rr ∂²/∂row² + ½ c_cc ∂²/∂col² + c_rc ∂²/∂row∂col.
  - Against brute-force pooling of spline-shifted frames, the second-order blur leaves 15% of the blur (2% or less of the motion's effect).
  - At SD 0.25 px, in-plane blur is 4% of the shift's effect on the baseline for τ 1.5–4 frames, and 15% for jitter at τ 0.3–1 frames.
- `focus_sd_px2`: focus fluctuations, b_r ∂²/∂row² + b_c ∂²/∂col² of each frame (px²), with b = an isotropic part plus a part per axis (`focus_aniso` × its SD). Each part is a fast (τ 1.5–8 frames) plus a slow (40–320 frames) OU process. Check: drawn SDs of 0.19 / 0.21 px² read 0.16 / 0.20 with `residual_motion.py --blur`, and a rows–cols correlation of 0.71 slow and 0.60 fast (drawn 0.76). On the steepest quarter of pixels it changes the baseline by 2.3–3.0%, as in the real trials.

**Test** (`tools/motion_test.py`). One trial each of 780125, 803121, 878030 and 885233 is the template; the fast-brightness simulator with realistic low counts, as v6–v9 were trained on. Each template gives four trials from the same seed:

- none;
- fast: τ 1.5–4 frames, inside the 8 hidden frames;
- medium: τ 8–30 frames;
- slow: τ 80–320 frames, 1–4 s.

The SD is 0.25 px per axis. The baseline's motion part m = moved − static baseline is 6–10% of the baseline (RMS) on the quarter of pixels where it varies most ("moving" pixels). "Followed" is the slope of (baseline of the moving trial − baseline of the no-motion trial) on m, after removing each pixel's mean; 1 means the baseline follows the motion, 0 that it ignores it. A 17-frame running mean splits the slow part from the fast part. Moving pixels, mean ± SE over the four trials:

| motion | checkpoint | all | slow part | fast part |
|---|---|---|---|---|
| fast | v6r pretrained | 0.05 ± 0.03 | 0.12 ± 0.05 | 0.04 ± 0.03 |
| | v8 pretrained | 0.04 ± 0.03 | 0.11 ± 0.05 | 0.04 ± 0.02 |
| | v8 fine-tuned | 0.03 ± 0.02 | 0.09 ± 0.04 | 0.03 ± 0.02 |
| medium | v6r pretrained | 0.14 ± 0.05 | 0.20 ± 0.06 | 0.03 ± 0.03 |
| | v8 pretrained | 0.14 ± 0.05 | 0.20 ± 0.06 | 0.02 ± 0.02 |
| | v8 fine-tuned | 0.11 ± 0.04 | 0.16 ± 0.05 | 0.02 ± 0.02 |
| slow | v6r pretrained | 0.47 ± 0.09 | 0.49 ± 0.09 | 0.03 ± 0.03 |
| | v8 pretrained | 0.50 ± 0.09 | 0.52 ± 0.09 | 0.01 ± 0.02 |
| | v8 fine-tuned | 0.38 ± 0.07 | 0.40 ± 0.07 | −0.01 ± 0.02 |

- **No checkpoint follows fast motion.** The fast part is followed by 0.04 or less, whatever the motion's time constant.
- **Even motion over seconds is followed only halfway** (0.4–0.5), and less in background (0.21–0.30). The rest stays in data − baseline.
- The networks never saw motion in pretraining. Fine-tuning on real data, where it is small, does not teach it: v8 fine-tuned follows least.
- Without the no-motion trial, the slope of (baseline − static baseline) on m gives the same numbers within 0.03–0.08. The baseline's other errors correlate with m by chance, most in the slow part.

**Residual motion in the real trials** (`tools/residual_motion.py`, the five viewer trials).

- **Method.** Each kept frame of data − activity is fitted as the trial's mean image M, scaled and shifted: (1 + a) M − d_r ∂M/∂row − d_c ∂M/∂col, by least squares weighted by 1 / M.
- **Removing the noise.** Each half of the pixels (8 × 8 checkerboard) gets its own fit. Rigid motion is shared by the halves and noise is not, so their covariance gives the motion's variance free of noise.
- **Validation.** On the motion simulations the estimates match the true SDs to within 0.01 px; without motion they read 0.03–0.05 px.

| trial | rigid motion SD, rows / cols (px) | fast part | slow part | brightness a |
|---|---|---|---|---|
| 780125 | 0.10 / 0.04 | 0.06 / 0.03 | 0.08 / 0.03 | 4.6% |
| 803121 | 0.15 / 0.13 | 0.14 / 0.13 | 0.06 / 0.04 | 3.7% |
| 847983 (GFP) | 0.05 / 0.06 | 0.04 / 0.06 | 0.02 / 0.02 | 2.2% |
| 878030 | 0.18 / 0.20 | 0.16 / 0.17 | 0.06 / 0.09 | 4.2% |
| 885233 | 0.06 / 0.07 | 0.06 / 0.07 | 0.02 / 0.03 | 4.3% |

- **803121 and 878030 have rigid fast motion of 0.13–0.17 px SD per axis.** It is the same in the top and bottom halves of the field, and in the left and right halves. It is unchanged when the fit gets a free additive offset per frame.
- **Its power is spread over 0.5–40 Hz, most at 10–40 Hz**, up to the 80 Hz frames' limit. A flat spectrum like that is what per-frame errors of the registration would give; so would fast motion that the registration does not track. Either one shifts the whole frame.
- The other three trials have 0.05–0.1 px. 780125's slow row motion is not rigid: the top and bottom halves covary negatively, and so do the left and right halves.
- This agrees with the earlier per-frame shifts (`diag_gfp_motion`: 0.20 / 0.17 px in 803121 and 0.39 / 0.41 px in 878030). Those included the estimates' own noise, which is most of the per-frame variance.

**Local motion** (`tools/local_motion.py`, per block of 32 and 64 px: the block's displacement minus the field's; noise removed with two halves on a checkerboard within each block). The same estimator on the no-motion simulations is not zero: it reads 0.08–0.19 px fast and 0.04–0.12 px slow. Within a block, a brightness change that varies across a structure is indistinguishable from a shift of it: for a Gaussian blob, (x − x₀) G ∝ ∂G. The simulator's brightness fields therefore read as local motion. Real trials read more (64 px blocks, rows / cols):

| trial | fast: real / no-motion simulation | slow: real / simulation |
|---|---|---|
| 780125 | 0.11 / 0.12 vs 0.08 / 0.09 | 0.18 / 0.19 vs 0.04 / 0.07 |
| 803121 | 0.15 / 0.18 vs 0.10 / 0.13 | 0.19 / 0.23 vs 0.06 / 0.07 |
| 878030 | 0.27 / 0.22 vs 0.15 / 0.12 | 0.13 / 0.18 vs 0.09 / 0.05 |
| 885233 | 0.12 / 0.12 vs 0.11 / 0.12 | 0.11 / 0.09 vs 0.07 / 0.05 |

- **Slow local changes of this shape are 1.5–4× the simulator's in every session.** Over the simulator's level, they are about 0.07–0.22 px. That is more than the rigid slow motion.
- Fast local changes clearly exceed the simulator's only in 803121 and 878030 (by about 0.12 and 0.2 px), slightly in 780125. In 803121 and 878030 that is about as much as the rigid fast motion.
- Whether they are local motion, local brightness gradients or misfit of GIAnT's activity at edges, a block cannot tell. For the baseline, the first two are the same.

**Blur** (`residual_motion.py --blur`: second derivatives of M added to the per-frame fit, + b_r ∂²M/∂row² + b_c ∂²M/∂col², px²).

- **Motion within a frame should blur it along the motion,** by half the displacement's variance within the frame-formation kernel.
- **In the simulations the blur term is what it should be.** Without motion it reads 0.02 px². With rigid motion it is the shift's own second-order term, ½ d²: 0.05 px², correlation with d² 0.67.
- **The real trials have much more:**

| trial | blur SD rows / cols (px²) | isotropic / anisotropic | b_r–b_c correlation, slow / fast | effect on the steepest quarter of pixels: shift / blur (% of baseline) |
|---|---|---|---|---|
| 780125 | 0.15 / 0.11 | 0.11 / 0.08 | +0.59 / −0.03 | 3.3 / 3.6 (rows) |
| 803121 | 0.32 / 0.27 | 0.25 / 0.16 | +0.71 / +0.18 | 4.4 / 4.6 |
| 847983 (GFP) | 0.10 / 0.13 | 0.09 / 0.07 | +0.51 / +0.11 | 2.1 / 2.7 |
| 878030 | 0.19 / 0.15 | 0.11 / 0.13 | −0.21 / −0.16 | 5.1 / 3.8 |
| 885233 | 0.12 / 0.14 | 0.10 / 0.09 | +0.28 / +0.11 | 2.2 / 2.9 |

- **Blur changes the baseline as much as the displacement does,** slow and fast alike.
- **It is not in-plane motion blur.** It does not follow the frame's squared speed (correlation −0.06 to +0.11, and +0.25 in GFP) or d².
- **Sub-frame motion cannot make this much.** In a simulated trial with sub-frame jitter (τ 0.3–1 frames, seen SD 0.13–0.14 px, spread 0.21 px within the kernel), the blur fluctuates by 0.012 px² SD. That is 0.4% at the steepest pixels, against 3.9% for the shift. The real blur would need spreads of 0.5–0.8 px within frames.
- **The slow part is mostly isotropic** in four sessions, which is what focus (z) changes do. In 780125 it moves with the row displacement (+0.72) and dims the frame (correlation with brightness −0.61), as tissue moving obliquely would.
- **The fast part is not isotropic,** and its source is open.
- **It is not GIAnT's activity misfit:** its correlation with the field's total activity is weak (|r| ≤ 0.27), and GFP has it too.

**Whole-field correction afterwards** (scratch test on the motion simulations).

- **Method.** Estimate d(t) per frame from the whole field, from the raw movie; removing the true activity first changes nothing. Add the fast part of −d · ∇M to the network's baseline, shrunk by s² / (s² + n²). s² is the shared variance of the two halves' estimates and n² the field estimate's noise.
- **Precision.** The field estimate's error is 0.03 px (780125, 803121), 0.05–0.07 px (885233) and 0.09–0.11 px (878030).
- **Result.** RMS error of v8 fine-tuned against the moved truth, fast band, all pixels, in % of the baseline (v6r and v8 pretrained alike):

| motion | before | corrected | corrected, shrunk |
|---|---|---|---|
| none | 6.15 | 6.57 | 6.17 |
| fast | 10.92 | 7.68 | 7.61 |
| medium | 7.99 | 7.08 | 6.92 |
| slow | 6.43 | 6.67 | 6.36 |

- **The correction removes about three quarters of the excess error that fast motion adds.** With shrinkage it costs nothing without motion.
- **On the real trials the shrinkage factors are:** 0.97 (803121), 0.71 (878030), 0.86 / 0.54 (780125, rows / cols), 0.73 / 0.77 (GFP) and 0.52 / 0.44 (885233). That is the share of the rigid fast motion's variance that the correction would remove.
- The field-wide blur term could be corrected the same way (not tested).

**What this means.**

- Real displacement and blur each change the baseline by 1–5% (RMS) at the steepest pixels. The networks follow none of the fast part and about half of the slow part.
- Fast changes are zero-mean noise at edges, unless they are locked to the stimulus or to behaviour. Then they would show as activity in event-triggered averages; that is not checked yet.
- **Per-frame local detection is limited by photon counts.** From the field-wide fits, one frame's displacement is known to 0.07–0.1 px (780125, 803121, GFP), 0.2 px (885233) and 0.3 px (878030) from a 45 × 45 px neighbourhood (the network's reach), and 0.2–0.8 px from 20 px. The motion is 0.05–0.17 px. Even an ideal local detector would recover about two thirds of the fast motion's variance in 803121 and 10–30% elsewhere. Rigid motion is better estimated from the whole field.
- **Slow changes are detectable** (averages over 17 frames cut the noise 3–4×). The network can already see them, but it was never trained on them.

**Next.**

1. Pretraining with motion and focus in the simulations, at the measured sizes: rigid motion, smooth local motion, sub-frame pooling and focus fluctuations. Judge it with `motion_test.py`.
2. In the same retrain, try inputs that build in −d · ∇F0 and b ∇²F0:
   - pooled displacement and blur features: the deviation from the mean image projected on its gradient and second derivatives, over the existing rings, box excluded;
   - the mean image's derivatives as inputs.
3. Keep a whole-field correction with shrinkage as a separate cheap step for rigid motion.

## v9: twice the edge windows (2026-11-18)

**Run.** v8's recipe with `--edge_frac 0.5` in both stages instead of 0.25: from v6r pretrained, 3000 steps on simulations, then 1700 steps of fine-tuning with `--event_mask 0.5`. Selection kept step 2500 of pretraining and the last step of fine-tuning. Fine-tuning barely moved the selection score (0.905, against 0.913 at its start).

**Full evaluation** (as in the v8 table: means over sessions; bias in units of the trial's median pixel brightness, positive = baseline too low):

| | v6r pretrained | v8 pretrained | v8 fine-tuned | v9 pretrained | v9 fine-tuned |
|---|---|---|---|---|---|
| fast-brightness sims: support error above the oracle's | +17.6% | +3.6% | +15.4% | +2.4% | **+1.7%** |
| fast-brightness sims: leak | 0.136 | 0.106 | 0.136 | **0.098** | 0.122 |
| fast-brightness sims: support bias | −0.061 | −0.037 | −0.085 | −0.028 | −0.029 |
| activity-free sims: support / background bias | +0.050 / +0.011 | +0.049 / +0.017 | **+0.017 / +0.001** | +0.053 / +0.019 | +0.070 / +0.015 |
| real support pixels, error vs mean image | −7.9% | −8.2% | −8.0% | −8.2% | **−8.7%** |
| real background, error vs mean image | +0.3% | +0.5% | 0.0% | +0.5% | 0.0% |
| real background bias | +0.010 | +0.019 | 0.000 | +0.021 | +0.015 |

- **v9 fine-tuned is the most accurate checkpoint so far, on simulations and on real data.** Unlike v8's, its fine-tuning keeps the simulation accuracy (within 2% of the oracle). On real support pixels it beats v6r by 0.8 points against the mean image, and on real background it matches the mean image.
- **But it is biased low where nothing happens:** +0.070 at support pixels of activity-free simulations (v6r +0.050, v8 fine-tuned +0.017). v8 fine-tuned's unbiased baseline is not reproduced. It came from that run's checkpoint (step 600) or its edge share, not from fine-tuning as such.
- v9 pretrained is slightly better than v8 pretrained on fast-brightness simulations (error, leak, bias), slightly worse on activity-free ones, and the same on real data.

**Real trials** (`leak_check --real`): slope of the baseline's fast part on the activity at support pixels.

| | 780125 | 803121 | 878030 | 885233 |
|---|---|---|---|---|
| v6r pretrained | 0.031 | 0.072 | 0.002 | 0.043 |
| v8 fine-tuned | 0.033 | 0.054 | 0.013 | 0.041 |
| v9 pretrained | 0.027 | 0.063 | 0.014 | 0.039 |
| v9 fine-tuned | 0.030 | 0.056 | 0.027 | 0.043 |

As with v8: on real trials v9 follows the activity about as much as v6r.

**Trial edges** (`edge_pieces.py`, same trials and cuts): piece − whole, in % of the baseline, by frames from the cut; positive = the piece's baseline is higher. SEs as in the v8 section (first bin about 1–1.5 at support pixels in simulations, 1.5–2.6 on real trials).

| simulations | 0–8 frames | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| support, end of a piece: v8 pretrained | +4.2 | +3.3 | +1.6 | +1.0 | +0.5 | +0.3 |
| v9 pretrained | +3.8 | +3.0 | +1.5 | +1.0 | +0.4 | +0.2 |
| v8 fine-tuned | +2.2 | +2.5 | +1.4 | +0.9 | +0.4 | +0.2 |
| v9 fine-tuned | +4.3 | +3.5 | +2.1 | +1.4 | +0.5 | +0.2 |
| support, start: v8 / v9 pretrained, v8 / v9 fine-tuned | +1.2 / +1.0, +0.3 / +1.2 | +0.2 / +0.2, +0.4 / +0.5 | −0.5 / −0.4, −0.2 / −0.2 | −0.1 / −0.1, 0.0 / 0.0 | −0.1 / −0.1, 0.0 / 0.0 | 0.0 |
| background, end: v8 / v9 pretrained | +2.0 / +1.9 | +2.1 / +2.2 | +1.5 / +1.6 | +1.1 / +1.2 | +0.5 / +0.5 | +0.2 / +0.2 |
| background, end: v8 / v9 fine-tuned | −0.7 / +1.9 | +0.2 / +1.9 | +0.3 / +1.4 | +0.4 / +1.0 | +0.4 / +0.4 | +0.2 / +0.2 |
| background, start: v8 / v9 pretrained, v8 / v9 fine-tuned | +1.5 / +1.3, +0.8 / +1.2 | +0.3 / +0.4, +0.6 / +0.7 | −0.2 / −0.2, +0.1 / +0.2 | 0.0 / 0.0, +0.2 / +0.2 | 0.0 / 0.0, +0.1 / +0.1 | +0.1 |

| real trials | 0–8 frames | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| support, end of a piece: v6r pretrained | +5.2 | +3.9 | +1.9 | +1.3 | +0.7 | +0.1 |
| v8 / v9 pretrained | +5.0 / +4.6 | +4.3 / +4.0 | +2.1 / +2.1 | +1.4 / +1.4 | +0.6 / +0.6 | +0.1 / +0.1 |
| v8 / v9 fine-tuned | +2.6 / +4.6 | +3.1 / +4.0 | +1.7 / +2.4 | +1.2 / +1.6 | +0.6 / +0.6 | +0.1 / +0.1 |
| background, end: v8 / v9 pretrained | +2.2 / +2.2 | +2.5 / +2.6 | +1.9 / +2.0 | +1.3 / +1.4 | +0.6 / +0.7 | +0.2 / +0.2 |
| background, end: v8 / v9 fine-tuned | −0.5 / +2.1 | +0.5 / +2.1 | +0.6 / +1.6 | +0.6 / +1.1 | +0.4 / +0.5 | +0.2 / +0.2 |
| support, start: v9 pretrained / fine-tuned | +0.7 / +0.8 | −0.1 / +0.2 | −0.6 / −0.4 | −0.2 / −0.1 | −0.2 / 0.0 | 0.0 / 0.0 |
| background, start: v9 pretrained / fine-tuned | +1.1 / +1.1 | +0.3 / +0.7 | −0.2 / +0.2 | −0.1 / +0.2 | −0.1 / +0.1 | +0.1 / +0.1 |

Against the true baseline (simulations), the support pixels in the last 8 frames of a piece sit 4.7 (v9 pretrained) and 5.3 points (v9 fine-tuned) above the checkpoint's mid-trial bias, as v8 pretrained's did (5.1).

- **Twice the edge windows does nothing measurable.** In the last 8 frames of a piece at support pixels, simulations show 5.0 (v7b, no edge windows), 4.2 (v8, a quarter) and 3.8 (v9, half). That trend is well inside the SE. Real trials show 5.2 (v6r), 5.0 and 4.6.
- **v9 fine-tuned has the edge bias of the pretrained checkpoints**, not v8 fine-tuned's halved one, so that came with v8's checkpoint, not with fine-tuning on edge windows.
- **So the edge bias is not a shortage of edge examples.** The mean loss is minimized by the conditional mean, and these simulations come from the training simulator. Yet the baseline sits about 5 points above the truth at the ends of pieces and close to it mid-trial. The network falls short of the conditional mean at edges however often it sees them. Next places to look: how the model represents frames beyond the trial edge (padding, validity input), or else a fixed correction. Real trials show the same profile as the simulations, so a correction calibrated on simulations would transfer. Until then, the first and last ~16 frames (0.2 s) of a trial carry a baseline that is 2–5% too high at source pixels.

**Localization on the simulations** (same harness and 8 trials as the v8 table):

| baseline | default threshold (8): precision / recall / F1, fast-brightness sims | same, default sims | best single threshold: F1 (threshold), fast | same, default |
|---|---|---|---|---|
| v6r pretrained | 0.82 / 0.81 / 0.81 | 0.87 / 0.78 / 0.82 | 0.82 (6) | 0.82 (8) |
| v8 pretrained | 0.80 / 0.84 / 0.82 | 0.79 / 0.80 / 0.80 | 0.82 (8) | 0.80 (10) |
| v8 fine-tuned | 0.79 / 0.80 / 0.80 | 0.82 / 0.78 / 0.80 | 0.81 (7) | 0.80 (9) |
| v9 pretrained | 0.80 / 0.83 / 0.81 | 0.79 / 0.80 / 0.79 | 0.81 (9) | 0.80 (7) |
| v9 fine-tuned | 0.82 / 0.83 / 0.83 | 0.82 / 0.80 / 0.81 | 0.83 (7) | 0.83 (9) |

- **v9 fine-tuned localizes best among the v8 and v9 checkpoints, and about as well as v6r.** At the default threshold it finds 248 of the 304 true sources (v6r 242), with 53 false ones (v6r 46, v8 pretrained 63). As before, the differences are within what eight trials can resolve. v6s fine-tuned, an older checkpoint, still scores highest (0.84 / 0.83).

**Decisions.**

- **Keep v6r pretrained as the default for now; v9 fine-tuned is the candidate to replace it.** It is the most accurate baseline on simulations and on real data, and it localizes about as well on the simulations. Against it: the activity-free bias (+0.070 against +0.050), and an edge bias about as large as v6r's. Switch once the flash test on real trials (780125 Path 2, as for v6r) shows it finds as many real sources with no more false ones.
- Keep `--edge_frac 0.5`: it costs nothing, and v9 pretrained is marginally better than v8 pretrained. But more edge windows will not remove the edge bias.

## Motion-correction offsets as predictors (2026-11-19)

**Question.** Could the motion-correction offsets predict baseline changes, and could a network learn the relation at each location? The exports carry, per frame: the microscope's online offsets (x, y, z, from the line headers); the offline registration's shifts (rows, columns); and its error (`frame/onlineMotion{X,Y,Z}shift`, `frame/motion_row`, `frame/motion_col`, `frame/rec_neg_err`). GIAnT's newest registration (compensated registration, GIAnT-MATLAB #43) corrects each line for its own online offset; these exports predate it.

**Test** (`tools/motion_covariates.py`, the five viewer trials). Covariates: the six offsets, their frame-to-frame changes, the offline motion's squared speed and the registration error.

**A. The frame's own fit** (brightness a, residual shift d and blur b per frame, as in `residual_motion.py --blur`). Correlations are noise-free, from the two halves:

- **Fast brightness** follows the registration error (r −0.48 to −0.91). That error is computed from the image itself. Fast brightness also follows the online z velocity (+0.36 to +0.61, in four trials). The network already sees a frame's brightness in the surround.
- **Fast blur follows the squared speed of the motion the registration removed:** r +0.38 to +0.51 along rows, in four trials. The R² of fast blur on all covariates is 0.2–0.33. The earlier finding ("not in-plane motion blur") holds for the residual motion only. Motion that registration corrects frame by frame still blurs each frame.
- **Frames in which the online offset switches have more fast blur:** row blur SD 0.155 against 0.089 px² in 780125, and higher in all five trials. The residual shift is the same in both kinds of frame. A switch within a frame blurs that frame, and compensated registration removes this.
- Slow brightness, shift and blur follow the online offsets in 780125 (R² 0.6–0.85: drift), less in the others.

**B. Per pixel, out of sample.** The residual after v9 fine-tuned's baseline (8-frame means, fraction of the baseline) is regressed per pixel on the covariates. The fit uses alternate 128-frame blocks and is scored on the others. The same regression with the covariates circularly shifted gives the chance level, which is subtracted. Share of the residual's variance explained, quarter of pixels with the steepest mean image:

| trial | frame's own fit (5) | offsets (12) | both | fast band (minus a 33-frame mean): own fit / offsets / both |
|---|---|---|---|---|
| 780125 | 0.6% | 1.7% | 1.8% | 0.5 / 0.8 / 0.9% |
| 803121 | 5.1% | 7.2% | 10.5% | 2.9 / 3.3 / 5.6% |
| 847983 (GFP) | 1.1% | 0.9% | 1.4% | 0.8 / 0.5 / 1.1% |
| 878030 | 0.7% | 0.5% | 1.0% | 0.5 / 0.9 / 1.5% |
| 885233 | 0.5% | 0.9% | 1.2% | 0.2 / 1.5 / 1.5% |

- **The offsets carry some information per location** beyond the frame's own fit, but little: at most 1.5% of the fast residual's variance, except in 803121 (3–6%).
- Much of the fast part comes from the online offsets, where 878030 and 885233 switch in 62–72% of frames. That is the switch blur above, which is fixed upstream.
- The slow part is drift. The network can follow it from its temporal context once it is trained on slow motion (v10).

**How a network would learn it per location.**

- The covariates would enter as frame-level input channels, spread over the window.
- The coefficients differ at every location, so the network would also need a per-pixel regression fitted in context: blind ridge regression on the context frames outside ±8. The convolutional trunks have no multiplicative path to fit those coefficients themselves.
- The simulator would have to produce covariates consistent with its motion.
- Every input path would have to carry them: exports, and `predict-registered` reading them from the alignment files.

**Decision: dropped.** It is too unwieldy for at most 1.5% of the residual variance in four of the five trials. Most of that is either fixed upstream (online switches) or visible in the images.

- v10b gets the physical version from the images instead: the surround's displacement and blur, mapped through the pixel's own mean-image derivatives (below).
- New exports should use GIAnT's compensated registration (`params.compensateOnline`).

## v10: motion in the simulations, motion features (2026-11-19)

**Simulator: local motion** (`local_sd_px`, `local_px`, `n_local_fields`, `local_tau_frames`). On top of the rigid shift there is now a smooth displacement field per frame. It has three smooth spatial fields per axis (spacing 20–60 px), each weighted by a fast (1.5–8 frames) and a slow (40–320 frames) OU process. The fields are scaled so that the drawn SD is the displacement's SD per pixel on average. Each frame of the baseline and activity is cubic-spline warped, like the rigid shift.

- Without it the simulator's output is bit-identical to before, with or without rigid motion and focus.
- The warp is exact (unit test).
- Moved − static baseline against −D · ∇B: slope 1.00, correlation 0.97 (780125 template, 0.4 px).
- A 718 × 94 × 94 training window takes 3.6 s to simulate with rigid motion, focus and local motion (1.35 s without). The 12 data workers keep up with the GPU.

**Training options:** `--motion_sd`, `--motion_tau`, `--focus_sd`, `--local_sd`. `--val_motion` and the evaluation kind `motion` (`motionpz` with realistic low counts) use the measured sizes (`train.MOTION_SIM`):

- rigid SD 0–0.2 px per axis, τ 0.5–40 frames;
- focus 0–0.25 px²;
- local motion 0–0.2 px each for its fast and its slow part.

**Model: motion features** (`--motion_features`, box model). For each pool scale (squares minus the box, as for the pooled features), each frame's deviation from the mean image M is fitted by weighted least squares as a M − d · ∇M + b_r ∂²M/∂row² + b_c ∂²M/∂col². The feature is the change the fitted shift and blur make at the pixel itself, for the frame and for the 8 frames around it. The pixel's own ∇M / M and ∂²M / M are also inputs.

- A shift brightens one side of a structure and darkens the other, which the fractional pooled features average away. These features keep it.
- They are computed in float32 outside autocast.
- They keep the box blind spot (gradient test), and a checkpoint without them warm-starts a model with them exactly.
- On a scene of Gaussian blobs shifted by (0.25, −0.15) px, the feature matches the true change at each pixel (slope within 15%, r > 0.95).

**Runs.** Both arms start from v6r pretrained, as v9 did, with v9's recipe and steps (3000 pretraining, 1700 fine-tuning), plus motion, focus and local motion in all simulated windows. Pretraining selects on the motion simulations.

- v10a: no other change.
- v10b: v10a plus the motion features.
- Both evaluate on real, free, fast, fastpz and motionpz windows. v10a also re-scores v9 (the v9 run is now a data asset) so the motion simulations compare like with like.

**Status.** Both runs finished in the afternoon, after a morning when runs with data assets failed to start on Code Ocean. Results: "v10 results" below.

## Flash test: v9 fine-tuned on 780125 (2026-11-19)

**Run.** As for v6r: `slap2-f0 predict-registered` with v9 fine-tuned for all 30 registered movies of 780125, then SILo with those localization baselines (GIAnT branch `localization-network-baseline`, 3460 s against 3252 s for v6r). Then `source_patches.py` and `source_flash_check.py` on v6r's sources and v9 fine-tuned's (one-to-one matches within 1.5 px), both paths.

| | Path 1: sources, passing | Path 2: sources, passing |
|---|---|---|
| found by both | 186, 183 | 139, 133 |
| only v6r pretrained | 12, 12 | 11, 10 |
| only v9 fine-tuned | 19, 19 | 15, 14 |
| **v6r pretrained** | 198, 195 (98.5%) | 150, 143 (95.3%) |
| **v9 fine-tuned** | 205, 202 (98.5%) | 154, 147 (95.5%) |
| for comparison: v6 fine-tuned (earlier test) | 192, 188 | 146, 141 |

- **v9 fine-tuned finds 11 more validated sources than v6r (349 against 338), with the same number that fail (10 each).** Against the union of passing sources, its recall is 0.94 on both paths, against 0.91 for v6r.
- The sources only one of the two runs finds pass the test as often as the shared ones (93–100%). The two baselines differ at the margin, and both margins are mostly real synapses.

**Decision: v9 fine-tuned replaces v6r pretrained as the default.** It meets the condition set in the v9 section: as many validated real sources (more), and no more false ones. It is also the most accurate checkpoint on simulations and real windows. What remains against it: a low baseline at support pixels of activity-free simulations (+0.070 against +0.050), and an edge bias as large as v6r's. v10 is judged against v9 fine-tuned from here on.

## Data available: iGluSnFR4f multiROI sessions on aind-open-data (2026-11-19)

**Survey** (`sessions/survey/survey_durations.py`; list in `sessions/slap2_iglusnfr4f_multiroi.csv`).

- Every bare `<subject>_<date>_<time>` prefix on the bucket (5,199) has its `data_description.json` read: 252 are SLAP2.
- 39 of those were not in the 2026-11-14 list. They are 9 iGluSnFR4s sessions, 10 ASAP7y (OpenScope) sessions, 15 iGluSnFR4f sessions holding only structural reference stacks, 4 new iGluSnFR4f multi-roi raster sessions (2026-11-17/18, "indicator testing") and one legacy duplicate.
- Recording time comes from every experiment `.dat` file's first and last line timestamps (52,427 files). Checks: a 780125 trial reads 28.0 s (2254 frames at 80 Hz), and 803121 reads 1,740 s on both paths.

**What qualifies** (iGluSnFR4f, multiROI raster, 2025 onward):

| | sessions | mice | recording | path-time (two DMD paths at once) | raw .dat |
|---|---|---|---|---|---|
| continuous | 98 | | 60.6 h | | |
| triggered trials | 42 | | 32.5 h | | |
| **all** | **140** | **32** | **93.0 h** | **186 h (669,451 s)** | **8.9 TB** |

- Sessions last 6–77 min (median 29.5). Per mouse: 0.3–14 h, most 1–5 h.
- Processed assets on the bucket: 69 sessions (52 h) are motion-corrected, 62 source-extracted, 11 processed. 68 sessions have none yet.
- Left out: 6 iGluSnFR4s multiROI sessions (2.3 h); 5 iGluSnFR4f sessions whose scan mode is in doubt (1.9 h); the voltage (ASAP, FORCEB) and GFP sessions.

**Against what the network trains on.** v9 trained on 1,015 s of path-time, from three sessions. Those three sessions alone hold 15,100 s, and the validation session 7,600 s. Each export was capped at 180 s per path (`--max_duration_s 180`). All qualifying sessions together hold about 660 times the current training data, from 32 mice instead of 3.

## Export plan: more real data, scaling and held-out tests (2026-11-19; launched at 15 min per session, see below)

**What may be used.** iGluSnFR4f multiROI raster recordings from 2025 onward, with two exclusions:

- **No reference stacks**, whatever the metadata says. Some sessions keep `refstack_*` acquisitions inside `dynamic_data`, and the export would take them today: `run_export.m` passes every `.dat` there to `buildTrialTableSLAP2`. An acquisition is a reference stack if its name says so (refstack, refStack, structure, reference), its annotation says `type: ref_stack` or `full-field raster`, or its `.meta` is a simple raster or has `enableStack` set. One session whose metadata calls it multiROI is dropped for this reason (838410_2026-03-19, annotation `type: ref_stack`).
- **No session with an integration scan in any acquisition.** That is any Integrate ROI in any `.meta`, even alongside raster ROIs. This drops 15 sessions: 11 already listed (mice 880917, 880918, 890921, with 1–11 Integrate ROIs each), and all 4 new sessions of 2026-11-17/18 (1–9 Integrate ROIs on at least one path).

**What remains:** 125 sessions from 26 mice, 90.4 h of recording, 650,000 s of path-time (`sessions/slap2_iglusnfr4f_multiroi.csv`, minus the sessions above). The mice fall into five cohorts:

- 2025, jRGECO1a, triggered: 776266, 776270, 780125, 787725, 794237;
- 2025, RCaMP3, triggered: 796630, 801381, 828408, 828409, 829704;
- 2025, no red channel, continuous: 803496, 804730, 804733, 810196;
- 2025, RCaMP3, continuous: 803121, 809047;
- 2026, RCaMP3, continuous: 826033, 834788, 838410, 867430, 876767, 878029, 878030, 885233, 885234, 885235.

**Phase 1** (`sessions/export_phase1.csv`): 17 sessions from 17 mice, one session each.

| role | mice | cap per path | path-time |
|---|---|---|---|
| training | the 3 current training mice (780125, 803121, 885233) and 6 new ones, one per cohort (776266, 828408, 803496, 809047, 826033, 867430) | 30 min | 30,700 s (30× the current 1,015 s) |
| validation (selects checkpoints) | 878030 (as now), 794237, 804730, 834788 | 10 min | 4,800 s |
| test (reported only, never used to select) | 776270, 810196, 829704, 876767 | 10 min | 4,800 s |

- Every cohort has mice in training, in validation and in test. No mouse is in more than one role.
- The GFP session 847983 stays the separate activity-free control.
- About 12 MB of export per path-second, so 0.5 TB in total.
- Compute: the capped exports took up to 12 machine-seconds per path-second, fixed costs included. That makes at most about 130 machine-hours, run as one computation per session; the longest is about 12 h.
- The remaining 108 sessions (17 training-pool mice) wait for the scaling result.

**Export changes needed first** (none made yet):

1. **Acquisition filter in `run_export.m`.** Build a folder of links to the allowed acquisitions and pass it to `buildTrialTableSLAP2`. The rules are those above. A session with any integration ROI is skipped whole. `run_info.json` lists every acquisition dropped and why.
2. **Caps per session from the manifest**, and 0 = no cap.
3. **Current GIAnT main with compensated registration** (`params.compensateOnline`; other new options off). The online offsets switching within a frame blur that frame; compensated registration removes this. The three current training sessions and 878030 are exported again the same way, so all runs see one kind of data.
4. **Trial statistics computed in the export run and stored with it.** Training spent 935 s on stats for 71 files, and phase 1 has about 1,500 files.

**Training changes needed:**

- Explicit splits: `--val_sessions` (today one session is drawn at random), with the test sessions never loaded.
- Keep every checkpoint (`step_<N>.pt` every 250 steps; today only `last.pt` and `best.pt`).
- An evaluation of all checkpoints on every held-out session, with bootstrap intervals over mice and windows.

**Experiment 1: does more data help, and is it amount or diversity?** All runs use the same recipe (v10's winner; that is v9's, see "v10 results"), steps, validation mice and test mice:

| run | training data | path-time | question |
|---|---|---|---|
| S0 | 3 mice, first 180 s per path (the current data, from the new export) | 1,000 s | baseline |
| S1 | the same 3 mice, up to 30 min per path | 10,000 s | more data, same mice |
| S2 | all 9 training mice, about 9 min per path each | 10,000 s | same amount, 3× the mice |
| S3 | all 9 training mice, up to 30 min per path | 30,700 s | both |
| S3-long | S3 with twice the steps | 30,700 s | is the step budget the limit? |
| S0, S3 seed 2 | repeats | | run-to-run noise |

- **Readouts on the test mice:**
  - real windows: error against the mean image, at support pixels and background;
  - simulations from test-mouse templates: error against the oracle, leak, bias without activity, edge bias, motion following (`motion_test.py`), localization;
  - the flash test on two test sessions, for the final candidates only.
- **Decisions:**
  - If S1 or S3 beats S0 by more than the seed-to-seed spread, export the rest (phase 2).
  - If S2 beats S1, diversity matters more than amount. Phase 2 then takes one or two sessions from every mouse before whole sessions.
  - If S3-long beats S3, longer training comes with more data.

**Experiment 2: do more held-out sessions help?** Today one validation session (48 windows) picks the checkpoint, and neighbouring checkpoints' scores differ by up to 0.07. From every checkpoint of every Experiment 1 run, scored on all 8 held-out mice:

- **Selection regret:** pick the checkpoint with 1 (878030 alone), 2 or 4 validation mice, and with 48 or 192 windows per mouse. Measure how much worse each pick scores on the test mice than the best checkpoint.
- **Agreement:** rank correlation of checkpoints and of runs between validation mice and test mice.
- **Resolution:** how many mice it takes to separate S0–S3 beyond the seed-to-seed spread.
- **Outcome:** how many held-out mice and windows are worth using from then on.

**Order:**

1. Export filter, caps and stats, and the training splits and checkpoints. Test them on one session.
2. Export phase 1.
3. Run S0–S3 and the repeats (about 9 GPU runs of about 6 h each; at most a few run at once on Code Ocean).
4. Evaluate, then decide on phase 2.

## Export phase 1: launched (2026-11-19)

**Settings** (the user's, 2026-11-19): the filter above; GIAnT main (9695d27) with compensated registration (`compensateOnline`) and WMF seeding with `wmfPeakth` 3; **15 min per session** (first 900 s); trial stats stored next to each trial (`slap2-f0 stats`, `*_stats_v5.npz`, found first by training wherever the data are mounted). The 17 sessions of `sessions/export_phase1.csv` run as one Code Ocean computation each.

**Why 15 min, and HDF5 movies.** GIAnT's working files must all exist at once (SiLo reads every trial). On 780125 (845 × 320 px canvas) they are about 600 MB per second of recording with TIFF movies: 30 min would be about 1 TB, against a 300 GB results volume. The registered movies are 87% NaN outside the ROIs and shrink about 9× as deflated HDF5 (GIAnT's `saveTif` false, lossless), which brings it to about 225 MB/s (the alignment files' uncompressed `varFacDS`, 2.4 GB per 28 s trial and path, is most of the rest). At 15 min that is about 200 GB plus about 20 GB of export. Each run logs disk use every 5 min (`logs/disk_usage.txt`).

**Data, at 15 min:** training 16,200 s of path-time (16× the current 1,015 s), validation 7,200 s, test 7,200 s. Experiment 1 becomes:

| run | training data | path-time |
|---|---|---|
| S0 | 3 mice, first 180 s per path | 1,080 s |
| S1 | the same 3 mice, 15 min per path | 5,400 s |
| S2 | 9 mice, 5 min per path | 5,400 s |
| S3 | 9 mice, 15 min per path | 16,200 s |

**Code** (commits 2417673, 42f2be5, ec96430):

- Export: `selectAcquisitionsSLAP2` / `slap2MetaInfo` apply the filter and give GIAnT a folder of links to the usable acquisitions (`removeLinkDir` removes the links without following them); `run_info.json` records each decision; `--compensate_online`, `--peak_method`, `--wmf_peakth`, `--save_tif`, `--stats`; `--max_duration_s 0` = no cap.
- Training: `--val_sessions` / `--train_sessions`, `--max_train_s` (first trials of each session and path), `--keep_every` (`steps/step_<N>.pt`); `evaluate --ckpt run=.../steps/step_*.pt` and `--per_window` (`windows.csv`, each window's 8-frame error sums, for bootstrap intervals).

**Local test** (780125, first 120 s = 5 trials, so SiLo used WMF): every stage ran, including the filter (one activity acquisition used), links, cleanup and stats. But the export QC changed against the old export of the same session (GIAnT d2fb85c, uncompensated, getActImPeaks, 7 trials):

| | old export | new export |
|---|---|---|
| sources, path 1 / 2 | 106 / 74 | 220 / 193 |
| activity gain | 0.78–0.86 | 0.53–0.63 |
| peak slope after the gain | 0.95–1.03, blur 0–0.75 px | 1.10–1.29 at blur 0 |
| event residual | 0.08–0.18 | 0.20–0.31 |

Two to three times the sources, and GIAnT's activity now overshoots the 80 Hz movie by about 1.7× (was 1.2×), with more event signal left in movie − activity. Likely cause: many weak WMF sources at threshold 3, whose noisy traces dilute the gain regression; compensated registration (a sharper movie) may add to it. A local diagnostic separates the two (compensated + getActImPeaks; uncompensated + WMF 3): see below.

**Diagnostic: WMF 3 causes the change; compensation does not.** The same 120 s of 780125 with the same exporter:

| | sources, path 1 / 2 | gain | peak slope | event residual |
|---|---|---|---|---|
| old export (GIAnT d2fb85c: uncompensated, getActImPeaks, 7 trials) | 106 / 74 | 0.78–0.86 | 0.95–1.03 | 0.08–0.18 |
| C: compensated, getActImPeaks | 99 / 77 | 0.78–0.86 | 0.97–1.02 | 0.11–0.21 |
| B: uncompensated, WMF 3 | 214 / 194 | 0.53–0.68 | 1.05–1.30 | 0.16–0.33 |
| phase 1: compensated, WMF 3 | 220 / 193 | 0.53–0.63 | 1.10–1.29 | 0.20–0.31 |

- **It is not weak sources pulling the gain down.** The slope of the movie on the written activity at each source's peak pixel is the same in every strength quartile (1.13–1.16 on path 1, 1.25–1.28 on path 2), and does not depend on how many sources are nearby. With WMF the activity is flatter than the movie for strong and weak sources alike. The gain (from the flux in a 4 px disk) fits the flux, and the peak pixel keeps 10–30% of the activity. The blur that should make up the difference is at its lower bound (0), so the exporter cannot sharpen.
- **The two training targets at the same events.** Both compensated runs have identical movies, so both targets can be read at the same pixels and frames. Events are the peaks of each method's own activity at its sources:

| events at | sources per trial | events | event size | left in WMF target | left in getActImPeaks target |
|---|---|---|---|---|---|
| path 1: found by both | 69 | 1,852 | 78 | 0.31 | 0.19 |
| path 1: only WMF | 150 | 5,136 | 23 | 0.13 | 1.00 |
| path 1: only getActImPeaks | 10 | 282 | 73 | 0.58 | 0.15 |
| path 2: found by both | 62 | 2,165 | 57 | 0.33 | 0.15 |
| path 2: only WMF | 130 | 5,239 | 27 | 0.20 | 0.99 |
| path 2: only getActImPeaks | 5 | 190 | 49 | 0.70 | 0.22 |

- **Net effect:** summed over these events (size × count × fraction left), the WMF target keeps about half as much event signal as the getActImPeaks one (path 1: 72k against 149k; path 2: 75k against 158k). The reason is that getActImPeaks misses about 140 weaker sources per path, whose events stay whole in its target. In exchange, WMF removes the strong synapses that both methods find only half as well (31–33% left against 15–19%). It also mostly leaves the few strong sources that only getActImPeaks finds (58–70% left). That fits WMF merging close pairs: on path 1, 89 getActImPeaks sources have a WMF source within 2 px, but only 69 WMF sources have a getActImPeaks source that close.
- Some events at the WMF-only sources may be noise peaks; the WMF validation put the false-source rate at 3% or less at threshold 3.
- The phase-1 exports keep WMF 3. What would improve them: WMF footprints that are as peaked as the movie and keep close pairs apart (GIAnT), after which a re-export would be worthwhile.

**Out of memory.** Three 2026 RCaMP3 sessions (867430, 876767, 878030) were killed about 20 min into registration with 32 MATLAB workers. They were relaunched with 12 workers (17:43). Runs now log memory use with disk use every minute (8b5e577).

**Disk test (finished after the launch).** Code Ocean's results volume grows as it fills: from 300 GB to 1,800 GB, with 1,500 GB written in 10 GB files and no failure (about 8 GB/min). The 15 min cap was not needed for disk. Phase 2 can use 30 min or whole sessions, as long as the run time allows it.

**Phase 1 results (2026-11-20).** 14 of 17 sessions exported: 28 session-paths, 1,175 trials, 6.85 h of path-time (900 s per path). Each run took 3.3 to 12 h: registration 0.5 to 1.3 h, SiLo 1.4 to 4 h, export 1.1 to 7 h. Two failures and one crash:

- 803496 and 804730 (train and validation, the only one-channel recordings) exported no trials. Every trial failed in `exportF0TrainingData`: `squeeze` dropped the channel dimension of SiLo's one-channel `mean_im`. The run still reported `ok`, and data assets were made (empty). Fixed (e83933f): `mean_im` is reshaped to channels × pixels, a path with one source no longer fails the same way, and `run_export` now fails a session in which no trial exported (`trials_exported`, `trials_failed` in `run_info.json`). Both relaunched (04:32).
- 828408 (train, RCaMP3) died with 32 workers at SiLo's localization of path 2 (12 trials at once, estimated 16.4 GB each, 209 GB free), most likely out of memory. Relaunched with 10 workers (04:16). The three relaunched with 12 workers peaked at 146 to 182 GB of 246 GB with the same 12 trials at once.

QC of the 14 (medians over trials, per session-path):

| | median | range |
|---|---|---|
| activity gain | 0.60 | 0.50 to 0.84 |
| peak slope after the gain | 1.13 | 0.99 to 1.34 |
| blur | 0 px | 0 to 0.75 px |
| event residual | 0.15 | 0.06 to 0.32 |

Over 15 min the QC is better than in the 120 s diagnostic on 780125 (gain 0.66 and 0.53, peak slope 1.09 and 1.27, event residual 0.15 and 0.23, for paths 1 and 2). The pattern is the same: most paths sit at blur 0 with the peak slope above 1, so WMF's footprints stay flatter than the movie. Four paths (794237 both, 826033 path 1, 810196 path 1) match the old getActImPeaks exports (peak slope 1.0, blur 0.5 to 0.75).

**Decisions (the user's, 2026-11-20).** WMF 3 stays, and Experiment 1 trains on these exports. Phase 2 also takes 15 min per session. The two empty assets and 828408's first failed run (225 GB of working files) were deleted.

**828408 ran out of memory again.** The relaunch with 10 workers died at the same step, SiLo's localization of path 2 with 10 trials at once. Memory rose from 23 to 209 GB of 246 within 5 min: SiLo's estimate (16.4 GB per trial) is too low for this session. Relaunched with 6 workers (08:33).

**Export about 6× faster, same output (dc4d38e).** The export took 1.1 to 7 h per session on Code Ocean, more than SiLo on some sessions. One trial of the 120 s test on 780125 took 94 s; the profile showed:

- `placeFootprints`: 46 s. For each of 90 placements per trial (sub-pixel offsets, then blurs), every source's footprint was copied out of the whole canvas, searched and interpolated on the whole canvas grid. Each footprint is now interpolated on a crop around it that holds every grid neighbour of its sample points, which gives the same values: 3.4 s.
- HDF5 writes: 25 s. Deflate 1 instead of 4 writes movie and activity 40% faster, with files 5 to 7% larger (lossless).
- Footprint reads: SiLo's `per_trial_profiles` is a dense [trials sources 1 rows cols] array, uncompressed and contiguous, with trials varying fastest on disk. Reading one trial walks the whole dataset, about 10 GB per path in a 15 min session, once per trial, so the cost grows with the square of the number of trials (1 GB here, with 5 trials). All trials are now read in one pass of contiguous column blocks, as sparse matrices.
- Two full pixels × frames double arrays (about 5 GB each) were made only to read some of their rows; only those rows are computed now.
- Trials are independent and now run in parallel (`--export_workers`, default 8, at most `--n_workers`), about 15 GB each.

| 780125, 120 s, 10 trials | time |
|---|---|
| old exporter | 922 s |
| new, one trial at a time | 456 s |
| new, 5 at once, deflate 1 | 164 s |

Every dataset, attribute and summary value is identical to the old exporter's (deflate changes only the file bytes).

On Code Ocean, 794237 (15 min, 2 paths, 64 trials) re-exported with the new code, same GIAnT commit and machine: the export took 9.7 min instead of 67, and the whole run 2.12 h instead of 3.05. Reading the footprints took 5 and 1 s per path, and memory peaked at 98 GB during the export (8 trials at once). All 27 per-trial QC values of all 64 trials are identical to phase 1. 794237 was one of the quicker exports (1.1 h); the slow ones (up to 7 h) should gain more, not measured. Notes for others: AllenNeuralDynamics/slap2-dev#63.

**Experiment 1, S0 and S1.** Their training mice (780125, 803121, 885233) are exported, so they can start before the rest. Launch files use v9's recipe (from v6r pretrained; 3000 + 1700 steps), `--train_sessions`, `--val_sessions 878030,794237,834788` for best.pt in every run (804730 joins the held-out evaluation), `--keep_every 250`, `--max_train_s 180` for S0, and `--max_hours` 5 and 4 (v10 was cut short at 3). A local run checked the arguments, the split and the checkpoints. The GPU capsule refused the update until its pending IDE change (Code Ocean deleting `.codeocean/environment.json`, since the Dockerfile had been edited by hand; the Dockerfile keeps the same packages) was committed. S0 started 2026-11-20 10:52; S1's first launch found no free GPU machine and is retried every 15 min.

**S0 and S1 crashed at their first validation (3c90dca).** Both ended after 12 min in the simulator's Poisson draw (numpy: lam value too large, i.e. NaN expected counts). 878030 Path 1 trial 27 has no noise statistics: gain, the noise correlations and the skew are NaN. The exporter's labeled mask (median-filtered mean image above 3x its 25th percentile over the canvas) covered every valid pixel in this dim trial, so the stats had no unlabeled valid pixels to work from. It is the only such trial among the 506 of S0's six sessions. Training and evaluation now leave out trials without finite noise statistics and name them. The exporter takes the percentile over the valid pixels when fewer than 5% of them would be unlabeled; normal trials are unchanged (the local 120 s export on 780125 is identical). Code Ocean marks a run "succeeded" whatever its exit code: these two exited with 1, so check `exit_code`. Both relaunched.

**All 17 phase-1 exports are done (2026-11-20).** The three relaunched sessions exported 96 trials (803496), 93 (804730) and 64 (828408, with 6 workers).

**S1 ran out of memory; S1 relaunched, S2 and S3 launched (ed47628).** The relaunched S1 was killed after 1.3 h with exit code 137 while S0 kept running. Each of the 12 training workers kept every trial and simulation template it had opened, about 8 MB per trial: S1 has 253 training trials, S0 about 40. On top of that, each of the 5 validation sets kept 12 persistent workers. Steps slowed from about 140 s to 500 s per 50 before the kill. Each worker now keeps at most 32 trials open, least recently used first out (the windows are unchanged), and validation workers stop after each validation. S2 (all 9 training mice, first 300 s per path) and S3 (9 mice, 15 min) use the same recipe and validation mice as S0 and S1.

**S2 and S3 crashed at start on one-channel trials (c91b440).** 803496 and 804730 store `mean_image` without the channel axis, so every reader got its first row; the export-time stats of those two sessions covered only the columns valid in that row. Readers now handle both layouts, those stats are recomputed at training time, and the exporter keeps the channel axis.

**S0–S3 finished (2026-11-21).** All ran the full 3000 + 1700 steps (exit code 0, 4.3–5.2 h). Best validation scores (the 3 validation mice, which also pick the checkpoint, so not a fair comparison):

| run | pretraining fast_balanced (step) | fine-tuning real_balanced_free (step) |
|---|---|---|
| S0 | 0.557 (2500) | 0.815 (1500) |
| S1 | 0.545 (2000) | 0.817 (1700) |
| S2 | 0.530 (3000) | 0.807 (1700) |
| S3 | 0.534 (2500) | 0.810 (1700) |

More mice help on the simulations (0.53 vs 0.55–0.56). The fine-tuned differences (0.01) are within the checkpoint-to-checkpoint noise, so the held-out evaluation decides. S2 and S3 each had one loss spike between steps 2850 and 2900 (running mean 77 and 99 against about 0.015; gradients are clipped at 1, and validation at 3000 was unaffected): one simulated window, identified below.

**The loss spikes: a GIAnT fit artifact on 803121 path 2 (093f9ee).** They were not limited to S2 and S3. S1's pretraining had five (steps 1150–2700), and fine-tuning had one each in S0 (step 700) and S2 (step 750). In 20 of 803121 path 2's 46 trials, a few dozen dim pixels carry a mean fitted activity of 100–1300x the movie's (6–14 counts), so the residual there is hugely negative. The simulator turned that residual's variance into baseline fluctuations up to 685x the pixel's mean (median file: 0.6x), and real windows had targets far below the movie. S1 trains on all of 803121, while S0 and S2 have only its first trials (trial 1: 147x). Training now leaves out pixels whose mean fitted activity exceeds 2x the movie's mean, and their neighbours: no loss weight in real windows, and no activity or excess noise in the simulator's templates. The simulated slow fluctuation is also capped at the pixel's mean. On S0's six sessions this masks pixels in 26 of 505 trials (median 58 pixels), and only 803121 path 2 has more than a few. S0–S3 were trained before the fix; the held-out evaluation does not include 803121. The artifact itself is GIAnT's to explain (a cluster of about 5x6 pixels near row 80, column 877 of the cropped canvas).

**Held-out evaluation, launched 2026-11-21.** Every kept checkpoint of S0–S3 on the 8 held-out mice (validation 878030, 794237, 804730, 834788; test 776270, 810196, 829704, 876767), 192 windows per mouse and kind, with per-window error sums (`--per_window`). Fine-tuning checkpoints (8 per run) are scored on real, sim, free and fast windows, one GPU run per S run. Pretraining checkpoints (13 per run) are scored on fast windows only, since fast_balanced is what picks them, in two runs. That is about 26 GPU-hours. With seed 0, the first 48 windows of each validation mouse are the ones training used, so Experiment 2's 48-versus-192 comparison comes from the same runs.

**Real windows drop each trial's first and last 2 s (10802bb, the user's call).** GIAnT does not fit the baseline well at trial edges, so the activity and the target (movie − activity) are biased there. Real windows now weigh 0 within `real_edge_s` (2 s) of a trial's first or last frame, in training and in validation and evaluation (checkpoints from before the option get the default). Real training windows are no longer placed at trial edges: `edge_frac` now applies only to simulated windows, whose true baseline is known, so the network still learns the edges. S0–S3 were fine-tuned with real windows at the edges (`--edge_frac 0.5`), so the next runs differ from them in this as well. The four fine-tuning evaluations were stopped after 15 min and relaunched on this code, so their real-window scores leave out the edges and the 803121-type artifacts. The two pretraining evaluations kept running on the earlier code: they score simulated windows only, which neither change affects.

## v10 results (2026-11-19)

All checkpoints are scored on the same windows: v10a's evaluation re-scored v9, and the mean-image errors of the v10a and v10b evaluations agree exactly. The sessions are 780125, 803121, 847983, 878030 and 885233. The table gives the change in 8-frame MSE against v9 fine-tuned, as the mean over sessions:

| | real support | real background | fast support | fastpz support | motionpz support | motionpz background | free support |
|---|---|---|---|---|---|---|---|
| v10a (= v6r pretrained) | +0.8% | +0.3% | +15.0% | +15.9% | +11.3% | −5.7% | +0.7% |
| v10b fine-tuned | +0.3% | −0.1% | +20.0% | +21.2% | +11.7% | −13.3% | +10.9% |
| v9 pretrained | +0.5% | +0.5% | +1.6% | +0.2% | −0.2% | −9.3% | +3.5% |

- **v10a is v6r pretrained, bit for bit.** No pretraining step beat v6r's start on the motion simulations: motion_balanced was 0.470 at step 0 and 0.49–0.52 afterwards. Fine-tuning then kept its start too: real_balanced_free was 0.894 at step 0 and 0.90–0.94 afterwards.
- **v10b**:
  - Pretraining's best was step 1000, at 0.459, 2% better than the start.
  - Fine-tuned, it ties v9 fine-tuned on real windows and is better on the background of the motion simulations.
  - It is worse at support pixels of every simulation (+11 to +21%), with a more negative support bias on real windows (−0.073 against −0.022).
- The 3 h limit stopped both pretraining runs at 2,443 and 2,359 of 3,000 steps, because simulated motion makes windows 2.7× slower. v10a's validation never came near its start, so the missing steps are unlikely to matter.

**Decision (by the rule set above): v9 fine-tuned stays the default, and Experiment 1 uses v9's recipe, with no simulated motion and no motion features.**


## Source detection with the network baseline: queued (2026-11-20)

**Done (2026-11-22):** see "Source detection with the network baseline: results (2026-11-22)".

The question: once the network supplies μ and σ, is SiLo's detection the right statistic for photon counts? SiLo computes a Z-score, applies the exponential matched filter and the difference of Gaussians (DoG), then sums the squares of local maxima. Scripts are in `tools/detection/`.

**Real data** (780125, 10 trials, 112 isolated sources). Each source's signal pattern comes from regressing the movie on its own GIAnT trace, cross-fitted over alternating 200-frame blocks. Detection d′ relative to SiLo's spatial filter:

| change | d′ |
|---|---|
| Gaussian without the DoG surround | +10% |
| weighting by brightness (raw counts, Z, 1/σ²) | within 2% of Z |
| template weighted by the mean image | +6% |
| isotropic template whitened for the stationary noise correlation (0.36 to the next column, 0.22 to the next row) | 0% |
| the source's own footprint | +22% |
| its own footprint, whitened | +35% (stationary correlation), +45% (local covariance) |

In time, the 24 ms exponential keeps 95% of the whitened matched filter's d′. So the Z weighting and the temporal filter are fine. The surround costs 10%, and the larger gains need the footprint's shape, which exists only after a first fit.

**Photon noise** (simulated, baseline known):

- **Gaussian thresholds:** at 0.03–1 photons per pixel and frame, the filtered statistic exceeds 4 SD 6–42× as often as Gaussian noise. 780125's median pixel gets 0.5–0.67.
- **Sign-flip null:** the negative tail is nearly empty, so a sign-flip null does not see the excess.
- **Today's noise model:** SiLo's Vb floor (VIF) shrinks dim pixels' Z to a variance of 0.13–0.6, which hides the problem.
- **With the network's σ:** without that floor, dim pixels' null activity image is 1.2–1.5× higher.

**Combining frames:** the sum of squared local maxima comes within 0.01–0.03 AUC of an oracle sparse-event likelihood for weak, frequent events. For rare strong events it scores 0.84 against 0.93 (0.3 Hz, 2 SD at the peak).

**Queued, in order.** All three are in GIAnT's SiLo (`localizeSources_vIM`), each as an option that is off by default. Each is tested with the integration capsule on the simulations with ground truth and on the 4 sessions.

1. **No DoG surround once the network baseline is in SiLo** (see "Network baselines in SiLo's localization").
   - The surround makes up for the moving median's bias; with an unbiased blind baseline it only costs sensitivity (+10% d′ without it).
   - Check that the activity image's 5×5 median subtraction still removes what the surround did (residual motion, shared brightness changes).
2. **A null calibrated per pixel brightness.**
   - Per pixel, the null distribution of the activity image comes from a parametric bootstrap. Noise movies with the trial's baseline, gain, correlations and skew (`slap2_f0.simulate` matches these; with realistic low counts only since 2026-11-21, see the last section) go through the same filters.
   - Thresholds then mean the same false-positive rate on dim and bright pixels.
   - The bootstrap replaces the sign-flip FDR estimate (GIAnT-MATLAB#42).
   - A cheaper partial fix above 1 photon per frame: a skew correction computed from convolutions of the baseline.
   - Drop the VIF floor once this is in.
3. **A soft-threshold score.** Replace the sum of squared local maxima with the sum over frames of a sparse-event log-likelihood ratio, or of max(0, u − 2)², which does not add the energy of every noise maximum.

Later: a second detection pass with whitened footprint templates after GIAnT's first fit (+35–45% d′ for those templates), an extension of WMF's deblending.

**Architecture ideas from the DeepInterpolation study on Neuropixels:** nothing to adopt.

- **Two-branch blind spot with a centre-tap-zeroed spatial branch:** the v6 box blind spot already covers this.
- **Showing the neighbouring frames (omission0):** this keeps their spikes, but it would leak our events into the baseline.
- **Fold geometry, NAF blocks, L2 vs Charbonnier, spike weighting, training recipes:** probe-specific, or null or harmful in their tests.

Width was their largest replicated gain, and our model has 0.31 M parameters, so a wider run is the one cheap arm. Their lessons on evaluation carry over: reconstruction loss did not rank detection, and weak units lost the most.

## Same-frame neighbour correlations, and the low-count simulator (2026-11-21)

**Question.** Would each pixel's whole-trial zero-lag correlation with its neighbours, as an input, help the network follow fast artifacts and other spatially structured errors?

**Test** (`tools/neighbor_predictability.py`, `tools/neighbor_leak.py`; the five viewer trials). The target is the residual after v9 fine-tuned's baseline. It is predicted linearly from the same frame's deviation from that baseline at neighbouring pixels. Fits are cross-fitted on alternate 128-frame blocks, with the chance level (predictors shifted in time) subtracted, and frames within 2 s of a trial edge are not scored. Share of the residual's variance explained, single frames / fast part of 8-frame means:

| neighbours | coefficients per pixel | one filter for all pixels |
|---|---|---|
| ring 5–7 px away (visible to v9 in the output frame) | ≤ 0.4%; 1.0–1.3% at support pixels of 803121 | 0.0% |
| rings 2–4 px away (inside the box) | 0–1.8%; up to 6.6% in 803121 | 0–4.3% |
| the 8 nearest pixels (inside the box) | 31–36% / 38–54% | 31–35% / 34–48% |

- **What v9 can see holds almost nothing.** A per-pixel correlation map could add at most about 1%, and only in 803121, the trial with the most motion. This agrees with the motion covariates (at most 1.5%, 803121 3–6%) and with v10b's per-pixel motion features, which did not help.
- **The nearest pixels' share is shared photon noise from image formation.** In counts, the residual's correlation with the next column is 0.39–0.46 and with the next row 0.24–0.33 (the templates' rho_c and rho_r are 0.36–0.39 and 0.23–0.27). One filter for all pixels captures nearly all of it, and the GFP session (no activity) shows the same 31%.
- **Using the nearest pixels would put the events into the baseline.** A filter on the 8 nearest pixels that predicts the residual follows 70–73% of the pixel's own activity (support pixels, 780125 and 803121). Per-pixel coefficients still follow 28–33%, and all pixels within 4 px 11–14%. v9 follows 3–6%. This is what the box is for.

**Decision: no correlation input.** Neighbour covariance belongs in the detection stage's null (queued item 2): shared photon noise makes any spatial sum vary more than per-pixel σ implies.

**Simulator: realistic low counts lost half of the correlations.** Up to now, `photon_zeros` (training and validation of v7–v9 and S0–S3) worked as follows:

- it redrew only voxels with at least 2% expected zeros;
- the value above zero was lognormal;
- the draw went through a copula field with the template's own kernels, independent of the other voxels' filtered Poisson noise.

Its counts came out with about half the template's correlations and too much skew, which a simulated null would have inherited. Whole simulated trials, statistics as in `simcheck`:

| template | | ρ next row | ρ next column | ρ 1 frame | ρ 2 frames | F64 | skew | zeros | gain |
|---|---|---|---|---|---|---|---|---|---|
| 878030 | real | 0.233 | 0.386 | 0.602 | 0.245 | 2.67 | 4.80 | 0.424 | 12.36 |
| | before | 0.124 | 0.234 | 0.430 | 0.127 | 2.01 | 6.22 | 0.443 | 11.21 |
| | now | 0.230 | 0.384 | 0.601 | 0.243 | 2.47 | 4.40 | 0.443 | 12.35 |
| 780125 | real | 0.269 | 0.358 | 0.680 | 0.331 | 3.35 | 3.41 | 0.159 | 7.97 |
| | before | 0.169 | 0.239 | 0.548 | 0.222 | 2.87 | 4.93 | 0.167 | 7.84 |
| | now | 0.270 | 0.359 | 0.686 | 0.330 | 3.50 | 3.08 | 0.168 | 7.94 |

**Fix** (`simulate._photon_counts`, `Template.pz_kernels`):

- **Every voxel** of a low-count trial is drawn through one Gaussian copula field. Exact zeros come with probability exp(−mean/c), as before.
- **The value above zero is gamma, not lognormal.** In real dim pixels its skew is 3.1–3.5; a gamma with the same mean and variance gives 2.9–3.2, a lognormal 7–9. Gamma quantiles come from a table, since scipy's gammaincinv takes 3 s per training window.
- **The field's kernels are stronger than the template's**, so that the counts correlate as the template does. The mapping turns a latent correlation ρ into A(ρ) = Σ c_k² ρ^k / V, with Hermite coefficients pooled over 300 background pixels as the statistics pool them. The latent targets are A⁻¹ of the template's correlations, and the temporal kernel's F64 target is adjusted until the counts' inflation matches.
- **Cost:** a 718 × 94 × 94 window takes 1.06 s against 1.10 s before.

Checks:

- The default and fast simulations are bit-identical to before, so the held-out evaluation (kinds real, sim, free, fast; no low counts) is unaffected.
- `pz_legacy` (`--pz_legacy` in `train` and `evaluate`) reproduces the old draw bit for bit.
- New tests: a correlated, zero-inflated template is reproduced (correlations within 0.04, and closer than before), and the gamma quantiles agree with scipy within 0.5%.

**No retraining for this.** The next training run with `--photon_zeros` gets the new noise, in training and in its validation simulations. Runs compared like for like with S0–S3 (seed repeats) should pass `--pz_legacy`. The fastpz and motionpz evaluation kinds also change, and `--pz_legacy` re-scores them as before.

## Low-count simulator: skew, and artifacts where pixels leave the field (2026-11-21)

**Skew: the values above zero were too light-tailed.** With `--photon_zeros` the simulated skew was 8–10% below the template's.

- **Cause:** on real dim background pixels the values above zero (over their pixel's mean) follow a generalized gamma, θ·G^s with G ~ Gamma(k), at s = 1.25–1.5. Quantiles from 5% to 99.9% agree in all five viewer sessions and every zero-share bin. The gamma (s = 1) has a lighter tail and more values near zero: with the real moments it predicts a median pixel skew of 4.55, against 4.78 measured (878030).
- **Not the cause:**
  - the zero share: 1–2 points high in the simulation, which lowers the skew by under 1%;
  - the skew factor q: `photon_zeros` does not use it;
  - the copula: each voxel's marginal is exact. Correlated frames bias the measured skew down by about 5%, in real and simulated trials alike.

**Fix:** `SimConfig.pz_shape` = 1.4 (1 = the gamma).

- k comes from the positive part's CV through a table per s, θ from its mean. The gamma quantile table is raised to s.
- Mean, variance and zero share stay exact.
- `pz_kernels` derives the latent correlations from the new mapping.

Whole simulated trials (`simcheck` statistics):

| template | | skew | ρ next row | ρ next column | ρ 1 frame | ρ 2 frames | F64 | zeros | gain |
|---|---|---|---|---|---|---|---|---|---|
| 878030 | real | 4.80 | 0.233 | 0.386 | 0.602 | 0.245 | 2.67 | 0.424 | 12.36 |
| | gamma | 4.41 | 0.230 | 0.384 | 0.601 | 0.243 | 2.48 | 0.443 | 12.35 |
| | s = 1.4 | **4.79** | 0.231 | 0.385 | 0.601 | 0.242 | 2.49 | 0.443 | 12.20 |
| 780125 | real | 3.41 | 0.269 | 0.358 | 0.680 | 0.331 | 3.35 | 0.159 | 7.97 |
| | gamma | 3.09 | 0.270 | 0.359 | 0.686 | 0.330 | 3.50 | 0.168 | 7.94 |
| | s = 1.4 | **3.46** | 0.270 | 0.360 | 0.685 | 0.330 | 3.57 | 0.168 | 7.93 |
| 885233 | real | 3.60 | 0.243 | 0.377 | 0.667 | 0.315 | 3.06 | 0.220 | 9.79 |
| | gamma | 3.26 | 0.244 | 0.378 | 0.672 | 0.316 | 2.89 | 0.236 | 9.78 |
| | s = 1.4 | **3.62** | 0.244 | 0.379 | 0.672 | 0.317 | 2.96 | 0.236 | 9.71 |

- **Unchanged:** the zero share stays 1–2 points high and F64 within 7%. The gain reads up to 1.3% lower with the heavier tail.
- **Checks:** default, fast-brightness, motion and `pz_legacy` windows are bit-identical; `pz_shape=1` is bit-identical to the gamma draw.
- **Tests:**
  - the quantiles agree with scipy's `gengamma`;
  - a template whose positive part has s = 1.4 is reproduced within 2% of its skew, while the gamma is 10–11% low, as on the real templates.
- **No retraining for this:** as with 82860cb, the next `--photon_zeros` run gets it.

**Fit artifacts where pixels leave the imaged field.** The artifact mask missed four pixels on 804730 path 2, trial 38 (column 959, rows 282–285, next to the cluster).

- **Why:** they are missing from the movie in 25% of the frames, because the field's right edge shifts.
  - In exactly those frames GIAnT's activity reaches 1,000–1,890 counts, against a movie maximum of 80–185. GIAnT's fit is unconstrained there: SILo fills samples that have no data.
  - The activity decays over 4–5 frames once the movie returns: 228 counts on a movie of 20, so real targets of −200 with full weight.
  - Statistics skip frames without movie, so no mean, RMS or variance rule sees these pixels: mean activity 0.8–1.5 counts, residual variance 1.2–1.35× the movie's.
  - The simulator read the activity in every frame and put the spikes into its movie.
- **Missing frames are common otherwise, and harmless.** 8–29% of valid pixels miss some frames, mostly at the edges. Their activity there stays below the movie's maximum: at most 0.8×, and 99% below 0.35×, in nine trials of six sessions.
- **Activity far above the movie in frames that have movie** (the obvious per-frame rule) flags nothing beyond the existing mask in nine trials. The largest excess outside the mask is 5 SD: the decay above.

**Fix** (`stats.unfit_pixels`; no version bump, so no sidecar is recomputed):

- **With every sidecar:** after the mean rule and its 1-px dilation, the mask grows by up to 2 px through pixels that miss frames (`n_valid` below the trial's most complete pixel) and carry activity. Trials without a mean-rule artifact are unchanged.
- **With new stats:**
  - `trial_stats` also stores `movie_max` and `act_nan`, the largest activity in kept frames without movie.
  - Activity in a missing frame above twice the movie's maximum is an artifact wherever it is.
  - Older sidecars lack the two maps and are used as they are. A sidecar or overlay that has them comes first.

Pixels in the mask ("new stats" = recomputed with the two maps):

| trial | mask before | existing sidecars (growth) | new stats (growth + per-frame rule) |
|---|---|---|---|
| 804730 path 2, trial 27 | 105 | 127 | 136 |
| 804730 path 2, trial 33 | 135 | 156 | 162 |
| 804730 path 2, trial 38 | 106 | 125 | 125 |
| 804730 path 2, trial 42 | 113 | 119 | 119 |
| 780125, 803121, 847983, 878030, 885233 (one trial each) | 0 | 0 | 0 |

- **The flagged pixels:** column 959, rows 281–287: the four and the weaker pixels around them, in trials 38 and 27 alike.
- **No false positives:** on pixels that miss frames outside artifacts, activity in missing frames reaches at most 0.53× the movie's maximum in 803121, the trial with the most motion and 1,203 such pixels, against the threshold of 2.
- **The cause** (SILo's filled samples) belongs to GIAnT; a fix there is in progress (GIAnT-MATLAB branch `fit-artifact`).

**Decided (2026-11-22): existing data stays as it is.** The per-frame rule applies only to stats computed from now on. The growth rule already covers the 804730 case on the existing sidecars and on the `f0p1_sidecars` overlay, which has `n_valid` but not the two maps.

- If a session needs the per-frame rule later, run `slap2-f0 stats ROOT --out DIR`. It recomputes into the overlay folder every trial whose sidecar or cached stats lack the two maps, and a rerun resumes from that folder. Before the Copilot review fix (8b7f588), `--out` reused such sidecars and wrote nothing.
- A version bump would recompute all ~2,800 trials. A pass that computes only the two maps still reads the whole trial: half the cost of the full statistics (37 s against 74 s for an 878030 trial).

## Experiments 1 and 2: held-out evaluation results (2026-11-21)

**Runs.** All six evaluation runs finished: 7.3 h per fine-tuning run, 6.1 h per pretraining run. Each scored every kept checkpoint of S0–S3 on 192 windows per held-out mouse and kind.

**Scores** (`tools/heldout_eval.py exp1|exp2 RESULTS_DIR`):
- Each score is the 8-frame MSE as a % change against a reference, summed per mouse and pixel class. "Balanced" averages support and background, then mice.
- References:
  - real windows: the mean image (as in checkpoint selection) and SiLo;
  - simulations: the oracle, the window's true mean baseline. It is static, so "vs oracle" is the excess error over a perfect constant baseline.
- Intervals are 95%:
  - "mice": a hierarchical bootstrap, resampling mice and then windows within each mouse;
  - "windows": windows only, with these mice fixed.
- Differences between runs are paired on the same windows.
- Checkpoints:
  - "picked": the one training's validation chose (S0 step 1500; S1–S3 step 1700);
  - "late": the mean of the five checkpoints at steps 750–1700.

**Experiment 1, test mice** (776270, 810196, 829704, 876767). Balanced % change, with the mouse-level interval for S0 and S3:

| | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| training data | 3 mice, 180 s per path | 3 mice, 15 min | 9 mice, 5 min | 9 mice, 15 min |
| real vs mean image, picked | −3.2 [−4.0, −2.5] | −3.1 | −3.3 | −3.4 [−4.2, −2.6] |
| real: support / background | −5.9 / −0.4 | −5.8 / −0.4 | −6.1 / −0.5 | −6.3 / −0.5 |
| real vs SiLo, picked | −1.8 | −1.8 | −2.0 | −2.1 |
| sim vs oracle, late | +63 | +62 | +56 | +56 |
| fast vs oracle, late | +38 [+15, +59] | +37 | +32 | +31 [+15, +48] |
| activity-free vs mean image (the true mean there), late | −16 | −19 | −22 | −20 |
| leak at simulated support (mean image: 0.44) | 0.28 | 0.27 | 0.26 | 0.26 |

Paired differences of the late means, in percentage points of the reference's MSE (negative: the first run is better). Interval over mice, then over windows:

| | real vs mean image | fast vs oracle |
|---|---|---|
| S1 − S0 (amount, same mice) | −0.0 [−0.1, +0.1] | −1.0 [−5.2, +2.6]; [−2.1, +0.3] |
| S2 − S1 (diversity, same amount) | −0.2 [−0.4, +0.1]; [−0.2, −0.1] | −5.9 [−17.1, +4.8]; [−8.0, −4.2] |
| S3 − S0 | −0.2 [−0.5, +0.1]; [−0.3, −0.2] | −7.1 [−17.6, +3.0]; [−9.1, −5.7] |
| S3 − S2 (amount, 9 mice) | −0.1 [−0.1, −0.0] | −0.2 [−2.5, +2.1]; [−0.8, +0.3] |

- **More mice help; more time per mouse does not.**
  - S2 and S3 beat S0 and S1 on every readout:
    - on fast simulations from the test mice by 6–7 points, a sixth to a fifth of the network's excess error over the oracle;
    - on the other simulations by 6–8 points;
    - on real windows by 0.2 points (0.4 over all 8 held-out mice).
  - S1 (3× S0's data, from the same mice) is no better than S0, and S3 is no better than S2.
- **Significance.**
  - Over windows, the S2 and S3 gains are clear.
  - Over mice, with 4 test mice, every interval crosses 0.
  - Over all 8 held-out mice, every subset of 3 or more gives the same sign (see Resolution below).
- **Real windows hardly separate checkpoints.**
  - The network is 3.1–3.4% better than the mean image (about 6% at support, 0.5% in background) and 2% better than SiLo.
  - All 32 fine-tuning checkpoints lie within 0.6 points.
  - The real target is the 8-frame mean of movie − activity, so most of its error is noise that no baseline removes.
- **Fine-tuning costs simulation accuracy.**
  - On fast simulations, fine-tuning's step 0 (the pretraining pick) scores +24 to +33% against the oracle; the late fine-tuning checkpoints score +31 to +38%.
  - In exchange, real windows improve by 0.1–0.3 points.
- **Checkpoint noise.**
  - Within a run, fast vs oracle moves 3–5 points (SD) between fine-tuning checkpoints, about the size of the S2/S3 gain, so single checkpoints compare poorly.
  - The seed repeats were not run, so the run-to-run spread is unknown.
- **Activity-free labeled pixels.** In two test mice (776270, 876767) and validation mouse 878030, without activity the network sets the baseline too low at labeled pixels outside the support:
  - its bias there is +0.15 to +0.28 (target − net, scaled units);
  - its MSE is 1.1–2.1× the mean image's at the picked checkpoints, and 8–9× at S0 step 500;
  - it expects activity wherever pixels are labeled. In the other mice the MSE is 0.4–0.9× the mean image's.
- **804730's simulations break the network.**
  - One simulated window per kind (sim window 36; fast windows 138, plus 135 and 68) gives errors up to 6×10⁵ times the mean image's, and dominates 804730's simulated scores.
  - It happens at every checkpoint, including fine-tuning step 0, which holds the pretrained weights.
  - On the pretraining evaluations' code (1034c10), those windows held GIAnT fit artifacts like 803121's: there the mean image's error was 3.4×10⁹.
  - With the artifact mask (093f9ee), the target is normal but the network's output is not, so some network input still carries the artifact.
  - **Diagnosed and fixed (same day).** 804730 path 2 has a GIAnT fit artifact like 803121's: about 10×10 pixels near row 284, column 950 carry fitted activity up to 3×10⁵ counts, on a movie of about 13 (trial 33: above 1000 counts in 1388 of 1497 frames).
    - 093f9ee's mask flags them and cleans the trial statistics, so the simulated mean image and variance map say these pixels are dim.
    - But the simulator copied each frame's activity from the trial file unmasked, so the simulated movie carried the artifact, and the network extrapolated from it.
    - Now no activity is simulated at flagged pixels, and real windows with the residual as input (`subtract_frac`, unused in the current recipe) show the movie there instead.
    - Reproduced locally from the four trials involved: the network's error on these windows drops from 160–18,000× the mean image's to 0.5–1.3× (S0 step 1500).
    - Four pixels next to the cluster in trial 38 still spike to 1890 counts. Their mean and RMS activity are within the rule's bounds, so catching them would need a per-frame statistic.
  - 804730 is left out of the simulated scores below; these evaluations ran before the fix.
  - The test mice's windows are identical on both code versions.

**Experiment 2: selection.**
- Regret is the test score of the checkpoint that the validation mice pick, minus the best checkpoint's, in percentage points.
- It is averaged over every subset of k validation mice and, for 48 windows, over the four disjoint 48-window blocks.
- Fine-tuning is selected on real windows (balanced vs mean image; 878030, 794237, 834788, 804730).
- Pretraining is selected on fast windows (balanced vs mean image; without 804730).

Each cell gives 48 / 192 windows per mouse:

| pool | test readout | random pick | 1 mouse | 2 mice | 3 mice | 4 mice |
|---|---|---|---|---|---|---|
| fine-tuning, all 32 checkpoints | real vs mean image | 0.30 | 0.12 / 0.08 | 0.01 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |
| | fast vs oracle | 9.1 | 7.4 / 7.0 | 4.0 / 3.9 | 3.5 / 3.3 | 3.3 / 3.3 |
| pretraining, all 52 checkpoints | fast vs mean image | 4.9 | 5.0 / 5.7 | 0.6 / 0.4 | 0.5 / 0.5 | |
| | fast vs oracle | 15.9 | 15.3 / 17.2 | 3.9 / 3.3 | 4.5 / 4.5 | |

- **Mice limit selection, windows do not.**
  - 48 and 192 windows per mouse pick about equally well.
  - One mouse is little better than a random pick, and in pretraining no better.
  - Two or three mice remove most of the regret on the readout that is scored.
  - Within one run (8 or 13 checkpoints that differ little), 3 mice leave anywhere from 0 to 100% of a random pick's regret.
- **Selecting on real windows does not select for simulation accuracy.** Within runs, the rank correlation between the validation mice's real score and the test mice's fast-vs-oracle score is −0.05 to +0.50. Between real scores it is +0.64 to +0.93.
- **balanced_free picks worse than chance.**
  - It is training's fine-tuning score, which adds activity-free labeled pixels.
  - In S0, S1 and S3 it picks worse than a random checkpoint on the test mice's real score.
  - Its labeled-pixel term follows the bias above, not real accuracy.
- **Resolution** (late means, all held-out mice; fast without 804730):

  | | real vs mean image | fast vs oracle | same sign across mouse subsets |
  |---|---|---|---|
  | S3 − S0 | −0.42 | −8.6 | every subset of 3+ mice; 95–96% of pairs; 71–88% of single mice |
  | S2 − S1 | −0.34 | −7.1 | 94–100% of subsets of 3+ mice; 86–96% of pairs; 71–75% of single mice |
  | S1 − S0 | −0.02 | −1.0 | not even across subsets of 4 mice |
  | S3 − S2 | −0.06 | −0.45 | not even across subsets of 4 mice |

**Against the plan's decision rules:**
- **Diversity: met.** S2 beats S1 by about as much as S3 beats S0. So phase 2 should first take one or two sessions from every available mouse, and 5 min per path is enough (S2 = S3).
- **Phase 2: open.** S3 beats S0 by more than the spread between checkpoints, and consistently across mice. The seed-to-seed spread, which the rule names, is unmeasured.
- **S3-long: not run.** At 3000 + 1700 steps the extra time per mouse adds nothing. S3-long would test whether more steps make it useful.
- **Selection: change it.**
  - Use 3–4 validation mice with 48 windows each.
  - Drop the labeled-pixel term from the fine-tuning score.
  - Since real windows barely separate checkpoints, weigh simulated windows from the validation mice into fine-tuning selection too.

## Export phase 2: launched (2026-11-21)

**The user's call:** go straight to phase 2, organised by mice, after fixing 804730. Experiment 1 says more mice help and more minutes per mouse do not. Phase 2 therefore takes one or two sessions from every training-pool mouse, at 15 min per session as decided on 2026-11-20 (training can cap shorter with `--max_train_s`).

**Sessions** (`sessions/export_phase2.csv`, 23 sessions, all training):
- **New mice (15 sessions).** The 9 mice that phase 1 left out: 787725, 796630, 801381, 804733, 828409, 838410, 878029, 885234, 885235.
  - Two sessions each, chosen far apart in time.
  - Only one session exists for 787725, 885234 and 885235.
  - 801381's two include its one continuous recording.
- **Second sessions (8).** One more session, on another day, for each phase-1 training mouse except 885233, which has only one session.
- **Excluded:**
  - held-out mice (validation and test): their sessions stay out of training;
  - 890920, and mice 880917, 880918 and 890921: integration scans or indicator testing.
- After phase 2: 18 training mice and 32 training sessions, counting phase 1's 9.

**Settings:**
- Same as phase 1: the data capsule at c91b440 (no export code has changed since); GIAnT pinned to 9695d27, phase 1's commit and still GIAnT's main; compensated registration; WMF seeding with `wmfPeakth` 3; trial stats stored with each trial.
- `--n_workers` 6 for 828408 and 828409 (828408 ran out of memory in phase 1 with 10), and 12 for the rest.
- Started 14:51–14:54, one Code Ocean computation per session. Each finished export becomes a data asset with mount `f0p2_<session>`.

**Before the next training:**
- Merge main into the GPU capsule. It needs 8bc88b6 (no simulated activity at GIAnT fit artifacts) and 82860cb (realistic low counts).
- Change selection as Experiment 2 suggests: 3–4 validation mice at 48 windows each, no labeled-pixel term, simulated windows in fine-tuning selection.

**Results (2026-11-22): 20 of 23 sessions exported, 3 rerunning.**
- **Out of memory in SILo's localization (4 sessions):**
  - 796630 and 801381 (2025-09-26) passed with `--n_workers 6`, and 828409_2025-11-20 with 2 (9.6 h).
  - Cause: SILo sized its pool from each path's first trial, which is often partial. 828409_2025-11-20's was a few frames long, so SILo estimated 1.2 GB per trial against at least 20 GB used. GIAnT-MATLAB PR #51 sizes the pool for the largest trial.
- **Out of memory in the exporter (3 sessions):** 787725_2025-02-26, 776266_2025-01-09 and 803121_2025-11-05.
  - They were killed after GIAnT had finished both paths: memory stood at 140–170 GB when the exporter opened its 8-worker pool, and peaked at 180–200 GB of 246.
  - Rerunning in full with `--export_workers 4`, since a run cannot resume from GIAnT's outputs. 787725 is a new mouse with no other session.
- **QC against phase 1** (per-path medians of the exporter's calibration):

  | | phase 1 (34 paths, 1,428 trials) | phase 2 (40 paths, 1,598 trials) |
  |---|---|---|
  | activity gain | 0.62 (0.50–0.86) | 0.66 (0.50–0.86) |
  | peak slope | 1.09 (0.99–1.34) | 1.03 (0.69–1.35) |
  | blur | 0 (0–0.75 px) | 0 (0–1.5 px) |
  | event residual | 0.13 (−0.01 to 0.32) | 0.12 (0 to 0.32) |

- **Trials where GIAnT's activity does not match the movie:** gain at its lower bound (0.50), blur at its upper bound (1.5 px), peak correlation 0.03–0.18, and event residuals down to −1.5 (activity above the events).
  - 780125_2025-03-18 path 1, 18 of 30 trials (2–18, 20, 21; mostly the first ones), and phase 1's 867430_2026-06-16 path 2, 12 trials (30 onwards). S0–S3 trained on the latter.
  - Their training targets (movie minus activity) are too low wherever activity is overestimated.
  - Trials where only the gain hits its bound and the correlation stays normal (about 0.37: 803121_2025-10-29, 804733_2025-07-25 and 885234 path 2) look fine.
  - `--exclude` works per session only, so it cannot leave out these trials alone.
- **Short paths:** 801381_2025-09-26 path 2 (12 of 32 trials), 838410_2026-03-18 path 2 (14 of 49), 801381_2025-05-29 path 2 (30 of 49). The exporter recorded no errors; it skips trials for which GIAnT produced no frames.
- **One-channel sessions:** 804733's exports keep the channel axis (mean image 1 × H × W, or 2 × H × W in its two-channel session). Their sidecars are therefore valid and are not recomputed.

**Trial quality filter (the user's decisions, 2026-11-22): training and evaluation leave out failed calibrations, and paths left with fewer than 4 trials** (`io.filter_trials`, on by default in `train` and `evaluate`).
- **Calibration:** a trial is left out if the exporter's peak correlation (attribute `peakR`) is below 0.3 (`--min_peak_r`).
  - Over all 3,026 trials of both phases, peak correlation is 0.30 or more for 2,992 (median 0.43). 30 trials lie at 0.03–0.18 and 4 at 0.20–0.27.
  - The 34 are 780125_2025-03-18 path 1 (20 trials, including two partial failures with blur 1.25 and gain 0.54), 867430_2026-06-16 path 2 (12), and two others between 0.20 and 0.30.
- **Paths:** a path with fewer than 4 usable trials is left out whole (`--min_path_trials` 4). This applies only to calibrated exports (trials with `peakR`), so older or synthetic files are never left out.
  - The user first asked to drop paths that lost many trials, then changed it: 780125 is an important test and development asset and stays.
  - No path of the current exports falls below 4. The shortest are 801381_2025-09-26 path 2 (12 trials), 780125_2025-03-18 path 1 (12 after the calibration cut) and 838410_2026-03-18 path 2 (14).
- `--min_peak_r 0 --min_path_trials 0` restores S0–S3's data.
- Runs print what was left out under "trial quality".

## GPU machine: re-evaluation (2026-11-21)

**Question (the user's).** Is g5.4xlarge (one A10G, 24 GB) still the right machine for the GPU capsule, or would a larger GPU be faster at a reasonable cost? Consider also the deeper network planned once phase 2's data are in.

**Where today's time goes** (S3's logs and the held-out evaluation runs, g5.4xlarge):
- **An S3-type run takes about 5 h:**
  - loading trial stats: 43 min;
  - 4,700 steps at 2.7 s: 3.5 h;
  - 14 validations: 0.7 h.
- **Stats loading is not the GPU.** S0 and S1 loaded their stats in 7–11 s. Runs that include a one-channel phase-1 session (803496 in S2 and S3, 804730 in the evaluations) take 16–43 min. Those sessions' export-time sidecars are stale, so every run recomputes them from the movies.
- **The GPU is the limit, not the data loaders.** Evaluation costs 0.46–0.49 s per window whether the window is real (read from disk) or simulated (about 1 s of CPU each, spread over 12 workers). An evaluation run (49,000 windows) takes 7.2 h.
- **Most of the compute is context.** The network processes 718 frames × 94² px per window, and the loss covers 192 × 48², so 7% of the processed voxels are scored.

**Profile** (`python -m slap2_f0.gpu_bench CKPT key=value ...`, or the grid `slap2-f0 bench CKPT`: the trained model's own configuration on random inputs of its window; local RTX 4060 Ti, 8 GB):
- **cuDNN picks a slow algorithm.** Half of a training step's GPU time (49%) was one cuDNN kernel, a direct algorithm for a convolution's backward pass, chosen by cuDNN's heuristics.
  - `torch.backends.cudnn.benchmark = True` lets cuDNN time the algorithms once per shape, and the window shape is fixed in training.
  - With it, a step is 2.1× faster: 1.88 → 0.88 s at 62² px, and 2.36 → 1.14 s at 70² px.
  - The forward pass alone, as in evaluation, gains only about 10%.
  - Neither the code nor S0–S3 had it on.
- **After that, memory traffic dominates.** Layout conversions to and from channels-last are 23% of GPU time, and element-wise kernels (residual adds in float32, bf16 casts, GELU) most of the rest. The convolutions themselves are a small share.
  - Bandwidth speeds this up in hardware, and `torch.compile` in software. Compile needs Triton, which is untested here because it isn't available on Windows.
  - Channels-last as is made it slower (1.04 s against 0.88 s), because the model's padding and slicing break the layout.
- **The model is memory-bound.** Extrapolated to the full window, the 4060 Ti would take 4.3 s per step against the A10G's 2.7 s at the same settings. Its memory bandwidth is half the A10G's (288 against 600 GB/s), and its compute is 0.7×.
- **Larger loss regions are cheaper per scored frame.** 448 output frames instead of 192 cost 20% less per loss frame.
- **Depth and width** (62² px, autotuning on):

  | variant | parameters | time per step | GPU memory | at the full window (scaled) |
  |---|---|---|---|---|
  | current | 0.31 M | 0.89 s | 4.5 GB | ~10 GB (A10G measured: 9.8) |
  | 2× depth | 0.59 M | 1.34 s (1.5×) | 6.3 GB | ~15 GB |
  | 1.5× width | 0.69 M | 1.53 s (1.7×) | 6.2 GB | ~14 GB |
  | 2× width | 1.23 M | out of local memory | 8.2 GB | ~19 GB |

  These sizes are with activation checkpointing. Without it, or with a larger loss region, they exceed 24 GB.

**Machines in use at AIND's Code Ocean** (capsules' `.codeocean/resources.json` on GitHub) and on-demand AWS prices, approximate:

| machine | GPU | GPU memory, bandwidth | vCPU / RAM | $/h |
|---|---|---|---|---|
| g5.4xlarge (now) | A10G | 24 GB, 600 GB/s | 16 / 64 GB | 1.62 |
| gr6.4xlarge | L4 | 24 GB, 300 GB/s | 16 / 128 GB | 1.54 |
| g6e.2xlarge | L40S | 48 GB, 864 GB/s | 8 / 64 GB | 2.24 |
| g6e.4xlarge | L40S | 48 GB, 864 GB/s | 16 / 128 GB | 3.00 |
| g5.12xlarge | 4× A10G | 4× 24 GB | 48 / 192 GB | 5.67 |

- **No A100 or H100 capsules were found.** AWS sells the A100 only in 8-GPU machines, which is far too large for a 1 M-parameter model at batch 1.
- **The L40S** has 1.44× the A10G's bandwidth and about 3× its compute, so a memory-bound model gains about 1.4–2×.
- **The L4** has half the bandwidth, so it would be slower here.

**Estimates (not yet measured on these machines):**
- Software fixes: `--stats_from` for the stale one-channel sessions, cuDNN autotuning, and on 48 GB no checkpointing (25% less work per step).
- Ranges carry the uncertainty of the A10G's autotuning gain (assumed 1.5–2.1×) and the L40S's speed relative to the A10G (assumed 1.4–2×).

| run | g5.4xlarge now | g5.4xlarge with the fixes | g6e.2xlarge with the fixes | g6e.4xlarge with the fixes |
|---|---|---|---|---|
| S3-type training, current model | 5.0 h, $8.1 | 2.4–3.0 h, $3.9–4.9 | 1.1–1.8 h, $2.4–4.0 | 1.1–1.8 h, $3.3–5.4 |
| the same, 2× depth | ~7 h, ~$11 | 3.6–4.6 h, $5.8–7.4 | 1.5–2.7 h, $3.4–6.0 | 1.5–2.7 h, $4.5–8.0 |
| held-out evaluation (8 checkpoints) | 7.2 h, $11.7 | ~6.0 h, ~$9.7 | 3.0–4.3 h, $6.7–9.6 | 3.0–4.3 h, $9.0–12.9 |

- **On g6e.2xlarge, 8 vCPUs** run about 7 data workers, about 7 simulated windows/s. A training step there consumes about 2.2–3.3 windows/s and evaluation about 3–4. Enough, but with the least margin of the options.
- **g5.12xlarge** could run an evaluation's checkpoints on 4 GPUs at once: about 1.6 h for about $9, with a small change to split checkpoints across GPUs. Training on it would need data-parallel code.

**Recommendation:**
1. **Software first.** cuDNN autotuning in training and evaluation, and `--stats_from` for 803496 and 804730. On today's machine this roughly halves a training run's time and cost. Phase 2's sidecars come from the fixed exporter, so they need no recomputing.
2. **Then move training to g6e.2xlarge (L40S, 48 GB).** At 1.4× the hourly price it should cost the same or less per run, and finish in about half the time of the fixed A10G.
   - The 48 GB matters most for the deeper network: no checkpointing, and larger loss regions.
   - g6e.4xlarge only if 8 vCPUs turn out to starve the GPU.
   - Not the L4. g5.12xlarge only if evaluation wall time matters.
3. **Confirm before switching.** One short benchmark job each on g5.4xlarge and g6e.2xlarge: the real model; autotuning; `torch.compile`; checkpointing on and off; batch 1–4; deeper and wider; larger loss regions. That is about 30 min and $2 in all.

**Benchmark results and decision (same day; these supersede the estimates above):**
- `run --mode bench` measured S0's fine-tuned model at its window (718 frames × 94² px, loss on 192 × 48²), and data loaders on 878030.
- One run on g5.4xlarge (A10G) and two on g6e.4xlarge (L40S); the two L40S runs agree within 0.5%.
- g6e.2xlarge is refused at AIND ("forbidden instance type"); g6e.4xlarge (16 vCPU, 128 GB, $3.00/h) is allowed.

| per window | A10G | L40S |
|---|---|---|
| training step, today's settings | 1.36 s | 1.37 s |
| + cuDNN autotuning | 1.32 s | 0.83 s |
| + `torch.compile` | 0.82 s | 0.49 s |
| + no activation checkpointing | 0.73 s (18.7 GB) | 0.44 s (19.2 GB) |
| forward pass (evaluation) | 0.37 s | 0.23 s |
| forward pass, compiled | 0.20 s | 0.12 s |
| 2× depth, compiled | 1.25 s | 0.73 s |
| 1.5× width / 2× width (autotuned) | 2.30 / 2.92 s | 1.47 / 1.83 s |
| 2× depth and 1.5× width | out of memory | 2.20 s (22.5 GB) |
| loss region 448 frames × 96² px | out of memory | 3.47 s (42.8 GB) |
| data loaders, 16 vCPU, 12 workers (simulated / real) | real 5.9 with 7 workers | 5.1 / 6.8 windows/s |

- **Autotuning:** it matters on the L40S (1.6×) and hardly on the A10G (3%). Without it, the L40S is no faster than the A10G. The 4060 Ti behaved like the L40S.
- **Compile:** `torch.compile` speeds up training steps 1.7× and forward passes 1.8×, on both machines.
- **Machine:** the L40S is 1.7× the A10G at equal settings, at 1.85× the price.
- **Batch size** does not help: time per window stays the same.
- **Memory:** 24 GB does not fit the uncompiled model without checkpointing, larger loss regions, or 2× depth with 1.5× width. 48 GB fits all of these.
- **Loss regions:** 448 frames × 96² px scores 9.3× the voxels of today's region in 4.2× the time, so it is 2.2× cheaper per scored voxel.
- **Data loaders:** they keep up with training. A compiled L40S training step without checkpointing uses 2.3 windows/s of the 5.1 available.
  - Compiled evaluation would want 8 windows/s on the L40S, so evaluation becomes data-bound at about 5.4 windows/s.
  - The windows are the same for every checkpoint. Generating each once and scoring all checkpoints on it would remove that limit.

**Estimates from the measurements:**
- A training run here is S3-type: 4,700 steps of 2 windows, 14 validations of 240 windows, 5 min start, no stats recomputing. An evaluation is 49,000 windows.
- Evaluation on the L40S is limited by the data loaders. Training without checkpointing is not measured for 2× depth compiled.

| | training run | evaluation |
|---|---|---|
| A10G, today's settings | 4.0 h, $6.50 | 5.1 h, $8.40 |
| A10G, compiled, no checkpointing | 2.2 h, $3.50 | 2.9 h, $4.60 |
| L40S, compiled, no checkpointing | 1.3 h, $4.00 | ~2.6 h, ~$7.80 (data-bound) |
| A10G, 2× depth, compiled | 3.6 h, $5.90 | 4.2 h, $6.90 |
| L40S, 2× depth, compiled | 2.2 h, $6.50 | ~2.7 h, ~$8.10 |

**Decision: the GPU capsule stays on g6e.4xlarge (L40S).**
- **Why:** a training run takes about 40% less time for 10–15% more per run. The deeper or wider network and larger loss regions need the 48 GB.
- **Code (4d3f593; GPU capsule d33555d):** training and evaluation now autotune and compile by default. `fast_model` falls back to eager without Triton or on a compile error; `--no_compile` and `--no_cudnn_benchmark` turn them off.
- **For the next training:**
  - add `--no_checkpoint` (19 GB of 48);
  - add `--sidecars /root/capsule/data/f0p1_sidecars` for 803496 and 804730, whose stale one-channel stats otherwise cost 16–43 min per run (see "Stats overlay" below; `--stats_from` was not suitable).
- **Evaluation:** until windows are shared across checkpoints, the A10G is the better value. It is about as fast, because the L40S waits for data, and costs 40% less. Switching back is a one-line change to `.codeocean/resources.json`.
- **Not yet confirmed:** compile has been measured in the benchmark, not in a full training run.

## Selection, evaluation and stats for the next training (2026-11-21)

**Checkpoint selection per validation mouse** (Experiment 2: the number of mice, not windows, limits selection):
- **Per-mouse windows.** Every validation set (`real`, `sim`, `free`, `fast`, `motion`) now draws `--val_windows` windows from each validation session separately. These are the first windows held-out evaluation draws for that session with the same seed.
- **`balanced`** is the mean over mice of each mouse's ratio, the mean of support and background (8-frame MSE against the mean image). The set columns of `metrics.csv` keep their names, as means over mice, and each mouse's score is logged as `<set>@<mouse>_balanced`.
- **Several sets with weights:** `--select_on` takes them, for example `real,fast` or `real:1,fast:0.5`. The score is the weighted mean of the sets' scores, and the column is named `real+fast_balanced`.
- **`--val_pooled`** restores pooled windows, as S0–S3 used.
- **Recommended for the next runs:** `--val_sessions 878030,794237,834788,804730 --val_windows 48 --select balanced`. Pretraining selects on `fast` as before, and fine-tuning on `real,fast`.
  - The weights wait for the fine-tuning analysis (session finetune-tradeoff). The fast score moves about 10× more between checkpoints than the real one, so equal weights let the simulations decide.
  - Do not use `balanced_free`: it picked worse than chance.
- **Cost:** 4 mice × 48 windows × 4 sets = 768 windows per validation.

**Evaluation scores all checkpoints on shared windows** (`evaluate_checkpoints`):
- Checkpoints with the same window configuration are scored on the same windows. Each session's windows are drawn once and scored by every checkpoint in turn, in chunks of `--share_chunk` windows (default 64, about 100 MB each).
- Checkpoints of one architecture share one compiled model and load their weights in turn. Compiling each checkpoint separately would recompile, and after torch's limit of 8 recompilations it falls back to uncompiled code.
- Compiled, the data loaders were the limit (about 5 simulated windows/s on 16 vCPUs). With 8 checkpoints the windows are now made once instead of 8 times.
- Same numbers as before: on the four local 804730 trials with two checkpoints, all 316 metrics and 264 per-window values are identical.

**Stats overlay for stale sidecars:**
- `slap2-f0 stats ROOT --out DIR`, or `run --mode stats`, writes trial-stats sidecars into an overlay folder, `DIR/<session>/<path>/<trial>_stats_v5.npz`, instead of next to the (read-only) trials.
- `train` and `evaluate --sidecars DIR[,DIR]` look there after each trial's own sidecar. Like sidecars, the overlay must match the trial's file size.
- This replaces recomputing the one-channel phase-1 sessions (803496, 804730) in every run, which took 16–43 min.
- `--stats_from` was not suitable: its cache key includes the mount path and modification time, and it copies a whole earlier run's cache (about 25 GB for S3).
- **The overlay for 803496 and 804730 exists:** data asset mount `f0p1_sidecars`, made by `run --mode stats` on the GPU capsule (189 trials in 66 min, 4.0 GB).
  - Next runs attach it and pass `--sidecars /root/capsule/data/f0p1_sidecars`. The session folders sit at the asset's root.
  - Checked: its sidecars all have `mean_image_axes`. Two 804730 trials computed locally with today's code give identical stats, and trials without a sidecar of their own load from the overlay without recomputing.
  - The export-time sidecars of these sessions differ, as expected, because they read only the mean image's first row: they lack `mean_image_axes`, and gain, noise correlations, activity trace and valid-pixel counts differ (movie and residual moments are identical).

## Low photon counts: the baseline sits low (2026-11-21)

**The finding (held-out evaluation, Experiment 1).** In activity-free simulations (`free`) of 776270, 876767 and 878030, the S0–S3 networks set the baseline too low at labeled pixels outside the footprint support:
- bias +0.15 to +0.28 (target − net, scaled units);
- 8-frame MSE 1.1–2.1× the mean image's (the mean image is the true mean there), and 8–9× at S0 fine-tuning step 500.

In the other five held-out mice the MSE is 0.4–0.9× the mean image's and the bias about 0.

**Data used:**
- one trial per path of each of the 17 phase-1 sessions (`tools/lowcount_charac.py`; stats through `load_stats`, so the stale one-channel sidecars of 803496 and 804730 are recomputed);
- the evaluation CSVs;
- network probes run locally on the RTX 4060 Ti (`tools/lowcount_probe.py`).

**It is not about labeled pixels: it is low photon counts.** Picked checkpoints of S0–S3 (mean of the four), activity-free windows, bias as a share of each class's baseline:

| mouse | photons per frame: support / background / labeled outside | zero frames at support | trial skew | bias: support / background / labeled outside | the same, in SD of an 8-frame mean | real background: net's bias minus the mean image's |
|---|---|---|---|---|---|---|
| **776270** | 0.53 / 0.28 / 1.76 | 10% | 3.6–3.7 | +10.0 / +3.6 / +5.6% | +0.13 / +0.03 / +0.13 | +0.028 |
| **876767** | 0.47 / 0.17 / 0.92 | 12% | 4.3–5.0 | +9.5 / +4.0 / +7.4% | +0.12 / +0.03 / +0.13 | +0.032 |
| **878030** | 0.24 / 0.17 / 0.87 | 36% | 4.2–5.0 | +10.7 / +5.7 / +4.6% | +0.09 / +0.04 / +0.07 | +0.062 |
| 794237 | 1.92 / 0.99 / 4.90 | 0% | 2.0–2.1 | +1.6 / +1.3 / +0.7% | +0.04 / +0.02 / +0.03 | +0.012 |
| 804730 | 1.74 / 1.34 / 3.23 | 0% | 1.6–2.0 | +1.3 / +0.9 / +1.8% | +0.04 / +0.02 / +0.06 | +0.017 |
| 810196 | 1.64 / 0.98 / 2.51 | 1% | 1.9–2.6 | +2.4 / +1.5 / +3.2% | +0.05 / +0.03 / +0.09 | +0.014 |
| 829704 | 1.07 / 0.52 / 2.18 | 1% | 2.6–3.0 | +1.8 / +0.4 / +0.9% | +0.03 / +0.01 / +0.03 | +0.007 |
| 834788 | 1.01 / 0.56 / 4.80 | 3% | 2.7–2.8 | +2.7 / +1.4 / +0.7% | +0.05 / +0.02 / +0.03 | +0.013 |

- **The three mice are the dimmest.** They have under 0.6 photons per frame at footprint support, 10–36% zero frames there, and trial skew 3.6–5.0.
  - Every other held-out mouse has at least 1.0 photons per frame at support, and skew of at most 3.0.
  - S0's training mice: 885233 0.41–0.49, 780125 0.65–0.72, 803121 0.89–1.04. S2/S3 add 867430 (0.21–0.55) and five mice at 0.5–2.4.
- **Every class is low, by 4–11% of its baseline.**
  - Labeled pixels outside the support are the brightest structures, at 2–5× the trial scale (support 1.0–1.4×).
  - So the same relative bias is largest there in scaled units, and the mean image is most accurate there. That is why the labeled class stood out.
- **Real windows show it too.** On real background of 878030, which has no activity, the network sits 0.06 (about 7%) below the mean image, against 0.01–0.02 in the bright mice.
- **In noise units it is small:**
  - at support and labeled pixels, 0.07–0.13 SD of an 8-frame mean (bright mice 0.03–0.09);
  - at background, at most 0.04 SD everywhere.
  - So it matters more for ΔF/F (a baseline 5–10% low) than for SiLo's Z-scores, where it is roughly uniform in space.

**Probes on activity-free simulations** (`tools/lowcount_probe.py`; windows of 64 frames × 24² px, so outputs are exact; the same windows for every checkpoint and variant). Bias as a share of the baseline, support / background / labeled outside:

| 878030, 48 windows | S0 fine-tuned (step 1500) | S0 pretrained (its pick = fine-tuning step 0) | v6r pretrained (S0's start) |
|---|---|---|---|
| as evaluated (`free`) | +8.1 / +5.9 / +3.9% | +10.6 / +10.1 / +5.4% | +4.6 / +3.1 / +1.8% |
| realistic low counts (legacy draw, as S0–S3 trained) | +5.6 / +2.5 / +3.1% | +7.4 / +5.4 / +4.2% | +2.7 / +0.8 / +1.1% |
| 4× the photons (gain / 4, same skew per photon) | +1.9 / +0.8 / +0.4% | +2.8 / +2.1 / +1.0% | +0.5 / +0.2 / −0.5% |
| flat field at the trial scale, no excess, variance factor 1 (32 windows) | +5.6 / +4.8 / +6.3% | | +3.4 / +2.7 / +4.0% |

876767 is the same (`free`): +5.7 / +5.1 / +6.3% for S0 fine-tuned and +3.2 / +3.2 / +3.6% for v6r.

- **Photons set it.** At 4× the photons it falls to 0.4–2%.
- **No structure is needed.** A flat field, with no dendrites, no excess and no variance-factor input, is as low as the real geometry. The network does not key on the labeled morphology.
- **The flat field's bias follows the photon count, in a training mouse too** (S0 fine-tuned, 32 windows; photons per frame at the trial scale in parentheses):
  - 878030 (0.2): +4.8 to +6.3%;
  - 776270 (0.45): +2.0 to +2.6%;
  - 885233, a training mouse (0.4): +1.5 to +2.5%;
  - 829704 (1.0): −0.6 to +0.2%.
- **The evaluation kinds overstate it a little.** `free`, `sim` and `fast` have no realistic low counts, which S0–S3 trained with. With them the bias is 10–60% smaller, but it stays.
- **It came with S0's pretraining.**
  - v6r (no low counts, the old export) has about half of it.
  - On the fast evaluation windows, the labeled-pixel bias in 776270 went from 0.01 (step 0) to 0.22 after 250 pretraining steps.
  - On the training mice's own simulated windows (`tr_lab_bias_net` in training's metrics) it rose from −0.005 at step 0 to +0.09…+0.25 (S0). In S3 it swings from −0.09 to +0.42 between checkpoints.

**Why.**
- **The network subtracts activity it cannot see.**
  - Every simulated training trial has activity at its footprints.
  - Below about 1 photon per frame an event is no larger than a single photon event, so neither the visible frames nor the variance maps tell whether a pixel is active.
  - The network then subtracts the activity it expects for pixels of that brightness, even on a flat field. Above about 1 photon per frame it can see that there is none.
- **Training barely penalizes it.**
  - The mean loss weighs each voxel by 1 / photon-noise variance, so a relative bias δ costs δ² × photons per frame.
  - At 0.2 photons a 5% bias costs as much as a 1.6% bias at 2 photons.
  - That also explains why the bias wanders from checkpoint to checkpoint.
- **878030 lies below the training range.** Its background and support (0.17–0.24 photons) are dimmer than anything S0's training mice provide, and its bias is the largest.

**Code (branch `labeled-bias`):**
- **Photon-count augmentation** (`SimConfig.photon_gain`, `train --photon_gain lo,hi`; off by default, drawn last so earlier configurations draw exactly as before):
  - Per virtual trial, the template's gain (counts per photon) is multiplied by a factor drawn log-uniform in the range. Baseline and activity in counts stay; photon noise variance, the photon event size and the counts per zero-count event grow by k.
  - Normalized by the trial scale, this is the noise of a dimmer session, from any template.
  - The window reports its gain, which goes to the network's gain input and the loss weights.
  - With `photon_zeros` the copula's kernels stay the template's, so correlations come out slightly weaker where k adds zeros.
- **"dim" evaluation kinds** (`evaluate --kinds freedim,fastdim,...`): the base kind's windows with a third of the photons. The bright held-out mice (1–2.5 photons per frame at support) then get a low-count readout at 0.3–0.8, the range of the three dim mice.
- **`mean_target` per class in `evaluate`'s output**, so the bias can be read as a share of the baseline. `tools/heldout_eval.py bias RESULTS_DIR` prints the picked checkpoints' bias per mouse, class and simulated kind (eval.csv only).
- **Tests:** a new `test_photon_gain` covers:
  - off by default, with unchanged draws;
  - noise variance k × gain × mean;
  - more exact zeros with low counts;
  - the dataset passing the gain on;
  - the dim kinds using the base kind's windows.
- The full suite passes: 77 tests before the rebase, 79 on top of 5ab43a9 (main's selection and evaluation changes).

**Local fine-tuning test.**
- **Setup:** S0's pretraining pick, fine-tuned 200 steps with S0's fine-tuning recipe; loss region 64 × 24²; one trial per path of S0's three training mice.
- **Control arm:** activity-free windows of 878030 / 876767 / 829704, 32 each:

  | | before (S0's pretraining pick) | after 200 steps (control) |
  |---|---|---|
  | `free`, support / background / labeled outside | +10.4 / +9.8 / +4.4%; +7.0 / +8.8 / +7.9%; +1.7 / +1.4 / +1.6% | +8.4 / +5.9 / +3.2%; +6.5 / +4.9 / +7.4%; +1.4 / −0.7 / +1.4% |
  | real background: net below the mean image | 12.3%; 10.0%; 2.7% | 8.2%; 5.8%; 0.4% |

  - Fine-tuning on real windows lowers it, mostly at background, but leaves the dim mice 3–8% low.
- **The two candidate arms did not finish.** Silent trials (`--silent_trial 0.3`) and photon gain (`--photon_gain 1,4`) stalled on the shared machine: all 32 cores and the 8 GB GPU were taken by other sessions' jobs, and steps took 8–20 s. So they are untested.

**Recommendation for the next batch: one arm against the planned control.**
- **The arm, "lowcount":** the planned recipe plus `--photon_gain 1,4 --silent_trial 0.2`, in both pretraining and fine-tuning. These affect only the simulated windows.
  - `--silent_trial 0.2` makes a fifth of the simulated trials activity-free. "Every pixel of this brightness carries activity" then stops being true in training, and where the network cannot see events it should subtract less.
    - This is the part aimed at the in-distribution bias (885233: +2% at 0.4 photons).
    - Expected cost: less subtraction at active pixels in dim sessions. Simulated support bias would go more negative, and the real support score shows the net effect.
    - v5a's silent regions "added nothing" on bright sessions and the GFP control, where events are visible. The test here is the dim mice.
  - `--photon_gain 1,4` takes every template down to as little as a quarter of its photons. The training mice (0.4–2 photons per frame at support) then cover 0.1–2, which includes 878030's 0.2.
- **Evaluate with** `--kinds real,sim,free,fast,freedim,fastdim` and read `tools/heldout_eval.py bias`. Decide in this order:
  1. Real balanced vs the mean image: no loss beyond about 0.1 point.
  2. `free` and `freedim` bias by class: in the dim mice, and in the dim versions of the bright mice.
  3. Real background bias of 878030 and 876767 against the mean image.
- **If only one change fits:** `--silent_trial 0.2`. The bias exists inside the training range, and phase 2's new 2026 RCaMP3 mice (878029, 885234, 885235) probably add dim templates on their own.
- **Selection:** the labeled-pixel term is already gone (`balanced_free` is not to be used; see the previous section). It followed this bias, not real accuracy.

## Edge bias: where it comes from, and an arm to train (2026-11-22)

**Question.** Every checkpoint since v6 puts the baseline 2–5% too high at footprint-support pixels in a trial's last 16 frames (sections "Bias at trial edges", v8, v9). Twice the edge windows (v9) did not help. Why, and what should the next training batch change?

**Method: truncated windows** (`tools/edge_windows.py`, new).
- **Draws.** Each draw is a new virtual trial from the training simulator: fastpz with `--pz_legacy`, as v9 and S0–S3 trained, on the four viewer trials as templates. One window per draw, with its 128-frame loss region in the trial's middle.
- **Three predictions per window:**
  - whole;
  - "end": every frame after the loss region removed (NaN, as past a trial's last frame);
  - "start": every frame before it removed.
- **Only the truncation differs:** same noise, activity and whole-trial maps. So end − whole and start − whole measure the edge effect alone, paired, with far less noise than a bias against the truth. This is `edge_pieces.py`'s cut, on many short simulated windows instead of a few whole trials.
- **The forward pass is split in two:** `model.parts` (everything the fusion layers get) and `model.head` (fusion layers and heads). The outputs are unchanged. This gives two read-outs:
  - the model's own split of the baseline: mu = base × exp(correction), with base = mean image + mix × (window mean − mean image);
  - **path swaps:** the truncated window's baseline recomputed with one input of the fusion layers taken from the whole window. The inputs swapped are the trunk branch on the missing side (the future branch at an end, the past branch at a start), the window statistics, or the same-frame context (half-planes, pooled features). Edge − swapped is that path's share.

**Result 1: the network itself puts the baseline too high at a trial's end, on the data it was trained on.** Edge − whole, in % of the true baseline, by frames from the edge (v9 fine-tuned: 16 draws; S0 fine-tuned step 1500: 8 draws; ± SE over draws):

| | 0–4 | 4–8 | 8–16 | 16–32 | 32–64 | 64–128 |
|---|---|---|---|---|---|---|
| v9 ft, support, end | +3.7 ± 1.0 | +3.6 ± 1.1 | +3.2 ± 1.0 | +2.1 ± 0.7 | +1.5 ± 0.4 | +0.6 ± 0.1 |
| v9 ft, support, start | +0.9 ± 0.4 | +1.0 ± 0.4 | +0.3 ± 0.3 | −0.3 ± 0.2 | +0.2 ± 0.1 | +0.2 ± 0.1 |
| v9 ft, background, end | +2.2 ± 0.5 | +2.2 ± 0.5 | +2.3 ± 0.4 | +1.8 ± 0.3 | +1.3 ± 0.2 | +0.7 ± 0.1 |
| v9 ft, background, start | +1.3 ± 0.3 | +1.5 ± 0.3 | +1.0 ± 0.2 | +0.5 ± 0.1 | +0.6 ± 0.1 | +0.4 ± 0.1 |
| S0 ft, support, end | +3.4 ± 1.3 | +3.2 ± 1.7 | +2.7 ± 1.4 | +1.2 ± 0.7 | +0.8 ± 0.4 | +0.5 ± 0.2 |
| S0 ft, support, start | +1.5 ± 0.5 | +2.2 ± 0.7 | +0.8 ± 0.3 | −0.2 ± 0.1 | +0.3 ± 0.1 | +0.3 ± 0.1 |
| S0 ft, background, end | +1.5 ± 0.7 | +1.6 ± 0.7 | +1.8 ± 0.5 | +1.0 ± 0.3 | +0.7 ± 0.2 | +0.5 ± 0.1 |

- **The same profile and size as `edge_pieces.py` found** on whole trials, simulated and real. For v9 fine-tuned, support, end of a piece: +4.3, +3.5, +2.1, +1.4, +0.5.
- **These windows come from the training simulator, so this is not a simulator–data mismatch.**
- **S0 (phase-1 data, trained before the real-edge cut of 10802bb) is no different from v9.**

**Result 2: it enters through the correction head, driven by the empty future branch.** v9 fine-tuned, end:

| | 0–4 | 4–8 | 8–16 | 16–32 | 32–64 | 64–128 |
|---|---|---|---|---|---|---|
| change of the log correction (× 100), support | +4.0 | +3.8 | +3.6 | +2.6 | +1.8 | +0.8 |
| change of the base (window-mean path), support | −0.2 | −0.2 | −0.2 | −0.1 | −0.1 | 0.0 |
| share of the future trunk branch, support | +2.9 ± 1.0 | +2.8 | +2.5 | +1.6 | +1.0 | +0.2 |
| share of the window statistics, support | +0.5 ± 0.3 | +0.5 | +0.6 | +0.5 | +0.5 | +0.4 |
| share of the same-frame context, support | +0.4 ± 0.1 | +0.4 | +0.2 | 0.0 | 0.0 | 0.0 |
| share of the future trunk branch, background | +1.3 ± 0.5 | +1.2 | +1.3 | +1.1 | +0.6 | +0.1 |
| share of the window statistics, background | +0.7 ± 0.1 | +0.7 | +0.8 | +0.8 | +0.7 | +0.5 |

- **The base path is not the problem.** The mix (0.25 at support, 0.19 in background) does not change at edges, and the one-sided window mean is not biased. So the candidates aimed at it would not help: padding, the window statistics' normalisation, and replicate or reflective filling of the missing frames. Reflective filling would also break the blind spot, since mirrored frames sit within the gap of other output frames.
- **Most of it comes from the future branch when its context is empty or partial:** 2.9 of 3.7 points at support, out to about 64 frames.
- **Two smaller paths:**
  - the one-sided window statistics add about 0.5 points at both ends, out to the window's 254 frames;
  - the half-planes add 0.4 points, within their 31 frames.
- **At a start, the missing past branch contributes nothing or a little negative.** What remains there (+1 point) is the statistics and the half-planes.
- **Reading.** The fusion layers are pointwise and shallow (two layers), and seem to add up the evidence each side brings.
  - Mid-trial, much of the activity evidence comes from the future branch: events seen after the output frame, which tell the correction how much of the mean image to subtract at a source pixel.
  - With the future missing, that subtraction falls short, most at source pixels.
  - Doing better needs an interaction: "if the future is empty, lean more on the past". The fusion can build that only weakly, from the empty branch's code through a GELU.

**Result 3: refits of the fusion on a frozen trunk** (`tools/edge_refit.py`, new): the current architecture cannot learn the edges, and edge features let it learn part of them.
- **Method.** The trunk of v9 fine-tuned (`model.parts`) is frozen and run once on simulated windows placed as in training: half of them at a trial's first or last frame (±64 frames). Its outputs are cached. Only the fusion layers and heads are then trained, from v9's weights, with training's loss.
- **Three arms on the same cache:**
  - ctrl: v9's architecture;
  - edge: with `--edge_features` (below);
  - gated: with `--edge_features`, but only the edge-gated head is trained (132 parameters), so a trial's middle cannot change.
- **Evaluation:** the truncated windows above, from separate draws (48 draws, 16 px), and the whole windows' error against the truth.
- **Two runs:** 128 cached windows for 1500 steps, and 384 (the same 128 plus 256 all at trial edges) for 3000 steps.

| edge − whole, % of the truth, 0–4 / 4–8 / 8–16 frames | support, end | background, end | support, start | whole windows: MSE / oracle, support bias |
|---|---|---|---|---|
| v9 fine-tuned, no refit (48 draws) | +3.6 / +3.5 / +3.3 | +2.0 / +2.0 / +2.4 | +0.7 / +0.7 / +0.1 | 1.22, +2.4% |
| 128 windows: ctrl | +2.2 / +2.5 / +2.3 | +1.4 / +1.6 / +2.0 | +1.0 / +1.2 / −0.1 | 1.27, +1.0% |
| 128 windows: edge | +1.2 / +1.6 / +1.0 | +0.2 / +0.5 / +0.3 | −0.4 / −0.3 / −2.2 | 1.34, +2.4% |
| 128 windows: gated | +1.4 / +1.3 / +1.4 | −1.1 / −1.1 / +0.7 | +3.5 / +3.7 / +2.0 | 1.24, +1.1% |
| 384 windows: ctrl | +2.8 / +2.8 / +3.4 | +1.4 / +1.4 / +2.5 | −0.8 / −0.8 / −0.7 | 1.30, +4.8% |
| 384 windows: edge | +2.3 / +2.4 / +2.6 | +1.0 / +1.1 / +1.5 | 0.0 / 0.0 / −0.5 | 1.33, +4.8% |
| 384 windows: gated | +3.9 / +3.8 / +5.8 | +1.9 / +1.9 / +5.2 | +5.2 / +5.3 / +5.2 | 1.22, +2.5% |

The 128-window rows were evaluated on the first 24 of the 48 draws. On those, v9 itself gives +2.8 / +2.7 / +2.3 at support and +2.0 / +2.0 / +2.1 in background at the end.

- **The current fusion cannot move the edge effect.** Refitting it on windows half or more at trial edges leaves the effect where it was (ctrl, both runs).
- **With edge features, the refit lowers the end effect.** Compared with ctrl on the same cache, it is lower by 0.4–1.3 points at support and 0.4–1.7 in background. That is with a frozen trunk and at most 384 windows.
- **The refits also shift the whole baseline, which confounds the gated arm.**
  - On uniformly placed training windows, weighted as the loss weighs them, v9 fine-tuned is 1.7% low in a trial's middle (the low activity-free bias of the v9 section). It is close to the truth at true trial edges: −0.1% after a start and +0.3% before an end, in the first 16 frames (about 30 windows per side, so ±1).
  - The ctrl and edge refits raise the baseline everywhere (support +2.4 points in the 384-window run) and overfit a little (MSE 1.22 → 1.30–1.33).
  - The gated head cannot touch a trial's middle. So it raises everything within 262 frames of an edge (the reach of its gates) instead, and at the truncated windows' support pixels, which were already high, the effect grows.
- **So the gated head alone is not the test.** Nor can a frozen trunk and a few hundred windows show how far a full training run would get. What the refits do show: the current fusion has no way to change edges apart from the middle, and edge features give it one.
- **The two biases interact.** In these simulations:
  - background pixels are low mid-trial, and the edge effect brings them close to the truth;
  - support pixels are slightly high mid-trial (+2.4% in these support-centred windows), and the edge effect takes them to about +6%.
  - Training weighs both. Judge an edge arm at support and background separately, on the paired effect (which the network's overall bias does not affect) as well as against the truth.

**The arm: edge features** (`--edge_features`, `ModelConfig.edge_features`; default off).
- **Per-side statistics.** The fusion layers also get the window statistics for each side separately (6 channels, all from frames outside the gap):
  - how much of the past and of the future window has data, on a log scale and within 16 frames of the gap;
  - each side's mean relative to the mean image.
- **Edge-gated corrections.** The baseline's and the noise's log corrections get g_past × e_past + g_future × e_future:
  - g is the share of that side's window without data (0 in a trial's middle, 1 when that side is empty);
  - e is a 1×1 head on the fused features.
  - This is the interaction the fusion lacks.
- **Exact warm start.** The new fusion columns and the head start at 0, so a checkpoint without them warm-starts exactly (`load_compatible`, tested).
- **Blind spot.** Tested at a trial edge and mid-window, slab and box.
- **Cost:** 6 fusion inputs and a 4-channel head, computed on the loss region only.

**Recommendation for the next training batch: an arm with `--edge_features`, otherwise the same recipe.**
- **Stages.** Run it in both stages: pretraining from v6r with `--edge_features` starts exactly as v6r, and fine-tuning continues from it. The cheaper fallback is fine-tuning only, which starts exactly as the pretraining pick.
- **No other change.** `--edge_frac 0.5` stays (simulated windows only).
- **Judge it against the same run without the flag:**
  - `tools/edge_windows.py` on the new checkpoints (fastpz, with the run's low-count draw): end and start effect at support and background. The aim is under 1% at support in the last 16 frames.
  - `edge_pieces.py` on the viewer trials (real), where the support end effect is +4.6% today.
  - The held-out evaluation, which must not lose accuracy in a trial's middle.
- **Not recommended:**
  - more edge windows (v9: no effect);
  - an edge-weighted loss (the same lever);
  - padding or filling of the missing frames: the base path is not involved, and reflective filling breaks the blind spot;
  - a fixed correction calibrated on simulations: the effect differs between checkpoints (v8 fine-tuned had half of it), pixel classes and ends.
- **What edge features cannot remove.** One-sided context carries less information on which pixels are active. So part of the support-pixel effect may be the right answer given less information. If so, it should shrink with the arm but not vanish, and background should reach zero first.
- **Until the arm is trained:** relative to the rest of the trial, the baseline in its first and last 0.2 s is 3–4% too high at source pixels and 2% too high in background, most of all at the end.

**Tools.**
- `tools/edge_windows.py OUT.npz --trials ... --ckpt name=path ... [--kind fastpz --pz_legacy]` measures any checkpoint's edge effect. It takes minutes on a free GPU (32 draws, 2 checkpoints). It saves partial results, `--summary` prints them, and `--need_gb` waits for free GPU memory.
- `tools/edge_refit.py` runs the frozen-trunk refits.
- **On this machine,** when the shared 8 GB GPU runs short, Windows pages GPU memory to the host and a forward pass takes minutes instead of 0.5 s. Both tools also run on the CPU (`--device cpu --threads N`).
- **CPU refits** use their own small AdamW: torch.optim's step probes the CUDA stream, which hangs while the full GPU opens a context.

## Fine-tuning trade-off: real-data gain against simulation accuracy (2026-11-21)

**Question.** In S0–S3, fine-tuning (v9 recipe: `--data mix --sim_frac 0.5 --lr 1e-4`, 1700 steps, `--event_mask 0.5`) gains 0.1–0.3 points on real windows and loses 5–7 points on fast simulations. Is fine-tuning worth it, and which recipe keeps both the simulation accuracy and the real-data gain?

**Data:**
- The held-out evaluation of S0–S3: every kept step, 192 windows per mouse and kind. `tools/finetune_tradeoff.py RESULTS_DIR` prints the numbers below.
- Test mice: 776270, 810196, 829704, 876767. "All held-out mice" adds the four validation mice. Simulated kinds leave out 804730.
- "Late" is the mean of the fine-tuning checkpoints at steps 750–1700. Scores are % changes of the 8-frame MSE, balanced over support and background, as in Experiment 1.

**The real-data gain is small but consistent, and almost all of it is at background pixels:**

| all 8 held-out mice | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| real vs mean image, step 0 → late | −2.55 → −2.73 | −2.54 → −2.75 | −2.77 → −3.09 | −2.85 → −3.16 |
| gain, 95% interval over mice and windows | −0.18 [−0.42, +0.02] | −0.21 [−0.41, −0.05] | −0.32 [−0.40, −0.25] | −0.31 [−0.49, −0.12] |
| real vs SiLo, step 0 → late | −1.14 → −1.31 | −1.12 → −1.32 | −1.36 → −1.68 | −1.45 → −1.75 |
| share of the gap to the oracle closed, background | 0.11 → 0.28 | 0.14 → 0.28 | 0.19 → 0.34 | 0.16 → 0.35 |
| the same at support | 0.60 → 0.60 | 0.59 → 0.61 | 0.63 → 0.68 | 0.66 → 0.69 |

- **The gap to the oracle.** The oracle (the mean image minus the trial's mean activity) is the best constant baseline. On real windows it is 8.1% better than the mean image at support and 2.0% at background.
- **Size.** Against SiLo, fine-tuning adds 15–25% to the network's advantage. The gain is significant over mice in three of the four runs, and the same against the oracle.
- **Timing.** It is learned in the first 250–500 steps, while the learning rate is still warming up, and then stays flat.
- **It corrects a level.**
  - At step 0 the network's baseline is too low at background, on real windows (bias +0.007 to +0.020, target − net) and on fast simulations (+0.011 to +0.023) alike. Fine-tuning brings both to about 0.
  - This looks like the low baseline at low photon counts ("Low photon counts: the baseline sits low", above): pretraining puts it in. If the "lowcount" arm (`--photon_gain 1,4 --silent_trial 0.2`) removes it, most of this gain may become unnecessary.
  - It is not a shift of `head_mu`'s bias, which moves by 0.0002. The whole trunk moves, 2.3% of the weights' norm (pretraining moves them about 9%).
  - Yet the fine-tuned output heads on the pretrained trunk carry half of S3's gain ("Weight averaging", below).

**Checkpoint noise and selection luck add to the simulation cost.** (Revised 2026-11-22: the weight averages below show that most of the cost is drift after all, and about 1 point is noise.)

| test mice, fast vs oracle | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| fine-tuning steps 0 / 250 / 500 / 750 / 1000 / 1250 / 1500 / 1700 | 33 / 33 / 35 / **43** / 32 / **44** / 38 / 35 | 32 / 32 / 36 / **39** / 34 / **42** / 35 / 37 | 26 / 31 / 26 / **36** / 30 / **35** / 27 / 30 | 24 / 37 / 35 / 31 / 28 / **39** / 27 / 31 |
| late pretraining steps (1500–3000): mean, SD | 34.1, 1.9 | 30.9, 0.7 | 30.6, 7.7 | 31.7, 7.5 |
| support leak, step 0 → late (simulated support; mean image 0.44) | 0.28 → 0.29 | 0.27 → 0.28 | 0.26 → 0.28 | 0.24 → 0.27 |

- **Noise.** Fine-tuning checkpoints move 3–5 points (SD) between kept steps, as late pretraining checkpoints do.
- **Bad steps are shared.** Steps 750 and 1250 are bad in S0–S2, and 1250 in S3.
  - Training draws each window from (seed, index), so all runs see the same order of real and simulated windows and the same simulation draws.
  - The runs' common deviation correlates with the share of real windows in the preceding 25–50 steps (r = +0.7, over 7 steps).
- **Bad checkpoints are bad on both readouts.** Within runs, the test mice's real and fast scores rank-correlate +0.7 (S0, S2, S3; S1 0.0). The bad checkpoints also let more of the activity into the baseline (leak 0.29–0.31, against 0.24–0.28 at step 0).
- **Step 0 had the selection's luck.**
  - It is pretraining's pick among 13 checkpoints, chosen on the validation mice's fast windows. On the test mice it is 0–7 points better than the late pretraining mean (S3: 24.5 against 31.7).
  - Fine-tuning selects on real windows, which barely rank fast windows, and so gives that luck back.
  - 2026-11-22: the soup of pretraining steps 2000–3000 scores like step 0 (+28.5 against +29.0). So step 0 sits near the centre of late pretraining. It is lucky only against single checkpoints, each of which is noisy.
- **The good fine-tuning checkpoints cost little.** Picking each run's best checkpoint on the test mice's own fast windows (step 0 included, so an upper bound) gives +28.6 against step 0's +29.0, and keeps part of the real gain (−3.16, against −3.01 at step 0 and −3.24 late).

**Selecting on both readouts** (fine-tuning checkpoints with step 0, chosen by the validation mice's real score + w × their fast score, both balanced against the mean image; read on the test mice, mean of the four runs):

| choice | steps (S0–S3) | real vs mean image | fast vs oracle |
|---|---|---|---|
| step 0 | 0, 0, 0, 0 | −3.01 | +29.0 |
| late mean | | −3.24 | +34.6 |
| real only (w = 0) | 250, 750, 1000, 1000 | −3.31 | +32.5 |
| real + fast, any w from 0.03 up, and fast only | 250, 750, 500, 1000 | −3.30 | +31.5 |

- Selection on both keeps the whole real gain and halves the simulation cost.
- Real alone already does most of it, because real and fast co-vary within runs. Fast decides where real cannot (S2).
- The weight hardly matters: every w from 0.03 to fast alone picks the same checkpoints.

**Weight averaging (scored 2026-11-22): averaging along fine-tuning does not help, but interpolating halfway back to step 0 does.**
- **What was scored**, for each of S0–S3, built from the kept steps (step 0 is the `--init` checkpoint):
  - soupFT, the uniform average of fine-tuning steps 750–1700 (5 checkpoints);
  - soupLate, a uniform soup of steps 1250–1700, which spans about the horizon of `--ema 0.998` but is not that EMA (see below);
  - WiSE-FT 0.5, which is 0.5 × step 0 + 0.5 × soupFT;
  - soupPT, the average of pretraining steps 2000–3000;
  - S3 only: WiSE-FT 0.25, soupFTall (steps 250–1700), and the trunk of one model with the output heads (`head_mu`, `head_mix`, `head_var`, `log_floor`) of the other.
- **How:**
  - `slap2-f0 average` built the models. `evaluate --per_window` scored them on the GPU machine, on the same 192 windows per mouse and kind as the held-out evaluation.
  - `tools/finetune_tradeoff.py RESULTS_DIR --averages WINDOWS_CSV` pairs them with the same run's fine-tuning steps.
  - **Check:** copies of S3's steps 0 and 1700, scored in the same evaluation, reproduce the held-out scores within 0.01 points on real windows and 0.1 on fast ones. The inputs and references are identical, so the difference is GPU rounding.
  - The tool's check line reads 1.0 only because 804730's simulations changed in between (8bc88b6). Every readout leaves that mouse's simulations out.

| test mice, mean of S0–S3: score (change from step 0, 95% over mice and windows) | real vs mean image | fast vs oracle |
|---|---|---|
| step 0 | −3.01 | +29.0 |
| late steps (mean) | −3.24 (−0.23 [−0.39, −0.05]) | +34.6 (+5.6 [−2.0, +13.5]) |
| selected on real + fast (above) | −3.30 (−0.30 [−0.40, −0.11]) | +31.5 (+2.6 [−0.6, +6.1]) |
| soupFT | −3.27 (−0.27 [−0.43, −0.09]) | +33.7 (+4.7 [−3.0, +12.6]) |
| soupLate (steps 1250–1700) | −3.25 (−0.24 [−0.42, −0.05]) | +34.5 (+5.6 [−2.4, +13.8]) |
| **WiSE-FT 0.5** | **−3.18 (−0.18 [−0.26, −0.08])** | **+29.3 (+0.3 [−4.1, +4.9])** |
| soupPT | −2.98 (+0.02 [−0.00, +0.06]) | +28.5 (−0.5 [−1.5, +0.4]) |

| change from step 0: real (all 8 held-out mice) / fast (test mice) | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| soupFT | −0.24 / +3.5 | −0.23 / +5.1 | −0.35 / +4.3 | −0.34 / +6.0 |
| WiSE-FT 0.5 | −0.15 / −0.1 | −0.16 / +0.8 | −0.21 / +0.5 | −0.24 / +0.1 |

| S3 only: change from step 0, real (all 8 mice) / fast (test mice) | |
|---|---|
| WiSE-FT 0.25 / 0.5 / 1 (soupFT) | −0.14 / −1.2, −0.24 / +0.1, −0.34 / +6.0 |
| step 0 trunk with soupFT heads | −0.17 / +0.4 |
| soupFT trunk with step 0 heads | −0.23 / +2.7 |
| soupFTall (steps 250–1700) | −0.28 / +7.2 |

- **Averaging along fine-tuning lands where the late steps are.**
  - soupFT and soupLate score like the late mean on both readouts. So most of the simulation cost is not checkpoint noise.
  - The centre of the fine-tuning steps is itself about 5 points worse on fast windows than step 0 (+3.5 to +6.0 per run). Noise adds only about 1 point (late mean +34.6, against +33.7 for soupFT).
  - This revises the reading above, which put the cost on noise and selection luck. Pretraining is the opposite: its soup scores like step 0.
- **Averaging the last ~500 steps does not help, but `--ema 0.998` is untested.**
  - Measured: soupLate, a uniform soup over about the EMA's horizon, does no better than the late steps.
  - Not measured: what `--ema 0.998` would do. The EMA starts at the initial weights and is updated at every step with exponential weights. It still holds 0.998^1700 ≈ 3% of the initial weights at step 1700, and about 50% at step 350.
  - So an early EMA checkpoint, picked by the real + fast selection, could behave like a WiSE-FT blend. soupLate cannot tell.
- **WiSE-FT 0.5 keeps two thirds of the real gain and almost none of the cost.**
  - Real: −0.18 [−0.26, −0.08] against step 0 on the test mice. The gain holds in every run (−0.15 to −0.24 on all eight mice). Against soupFT it gives back +0.09 [+0.01, +0.17].
  - Fast: +0.3 [−4.1, +4.9] against step 0, and −4.4 [−7.8, −1.2] against soupFT.
  - By class, on real windows: −0.21 at background and −0.15 at support (soupFT: −0.33 and −0.20).
  - On fast windows it still costs +2.0 [−0.0, +4.0] at support, and is level at background (−1.4 [−9.0, +7.7]).
  - Against selecting on real + fast (the steps above): real +0.12 [−0.05, +0.25], fast −2.25 [−4.20, 0.00]. It needs no selection, and it does not depend on which steps happen to be good.
- **Along the line from step 0 to the soup (S3):**
  - The real gain grows almost in proportion to the soup's share.
  - The fast score stays at step 0's up to 0.5, then rises. So the knee is at 0.5 or a little above it. 0.75 was not scored.
- **Trunk or heads alone (S3):**
  - The fine-tuned heads on the pretrained trunk give half the real gain at no fast cost.
  - The fine-tuned trunk with the pretrained heads costs 2.7 points on simulations.
  - WiSE-FT 0.5 beats both.

**Is fine-tuning worth it? Yes, as a short calibration on real data.**
- It buys 0.2–0.3 points on real windows, consistently across runs and mice: 15–25% of the network's advantage over SiLo, at background pixels.
- The 5–7 points it costs on simulations are avoidable:
  - About 5 come from the weights' move away from step 0. Interpolating halfway back to step 0 (WiSE-FT 0.5) removes them and keeps two thirds of the real gain.
  - About 1 comes from checkpoint noise.
- If the "lowcount" arm removes the low background baseline, rerun this comparison on it: fine-tuning may then add little.

**Recommended fine-tuning for the next training batch** (revised 2026-11-22 after the weight averages):
- **Training:** the v9 fine-tuning recipe with the new selection, as before: `--val_sessions 878030,794237,834788,804730 --val_windows 48 --select balanced --select_on real:1,fast:0.1`, plus `--val_fast` and `--keep_every 100`.
  - With w = 0.1 the two sets move about equally between checkpoints. In S0–S3 any w from 0.03 up picked the same checkpoints.
- **Deliver WiSE-FT 0.5 instead of best.pt.** Two averaging commands, no training (FT is the fine-tuning run's folder):
  - Average the kept steps from 800 on into a soup: `slap2-f0 average soup.pt "FT/steps/step_000[89]*.pt" "FT/steps/step_001*.pt"`.
  - Average the soup half and half with step 0, the `--init` checkpoint: `slap2-f0 average wise50.pt FT/steps/step_000000.pt=0.5 soup.pt=0.5`.
  - As a check before shipping, score it against best.pt on the validation mice (real and fast).
- **Not run in the next batch (a prioritization, not a negative result):**
  - The `--ema 0.998` arm. Its outcome is untested. soupLate shows only that a uniform soup over its horizon does not help, and the EMA differs (above). It costs a fine-tuning run, while WiSE-FT 0.5 gives the trade-off from the kept steps, tested and without training. Run it if WiSE-FT disappoints in the next batch.
  - `--l2sp`. It would hold back the drift during training, untested and at the cost of a run. WiSE-FT undoes it afterwards, tested and free.
- **Still not recommended:**
  - A lower learning rate, a higher `--sim_frac` or fewer steps. Like WiSE-FT, they shorten the move, but they leave single noisy checkpoints, which the soup averages out. The gain is in by step 500.
- **Optional:** score WiSE-FT 0.75, and 0.25 on S0–S2, on the same windows, to place the knee. This is one evaluation on the GPU machine, with no training.

**Code (PR #2):**
- `train --ema DECAY`: validation, best.pt, last.pt and the kept steps hold an exponential moving average of the weights, started at the initial weights. The raw weights are saved as `model_raw`.
- `train --l2sp L` (needs `--init`): after each step, the weights move back toward the initial ones by lr × L of the distance. This is decoupled L2-SP, like AdamW's weight decay but toward the start.
- `slap2-f0 average OUT CKPT[=W] ...`: the weighted average of checkpoints, from paths, globs and weights, for soups of kept steps and WiSE-FT interpolation (`pre.pt=0.5 ft.pt=0.5`). The network has no normalization buffers, so the averaged weights are a complete model.
- `tools/finetune_tradeoff.py RESULTS_DIR`: the tables above. Add `--averages WINDOWS_CSV` (a per-window table of models named `<run>@<variant>`) to score them against the same run's fine-tuning steps on shared windows (the weight-averaging tables). `--averages WINDOWS_CSV` alone gives paired summaries of any models scored on the same windows.
- Tests: `test_ema_and_l2sp` and `test_average_checkpoints`.

## Next batch (S4): arms, and the deep arm as depth without reach (2026-11-22)

**The deep arm (the user's intent):** more nonlinear processing of the same window in space and time, not a larger window or reach.
- **Layers after the combination matter most.** The branches, the window statistics and the same-frame context meet in two pointwise fusion layers. If they need to be combined in sophisticated ways, that takes more layers there.
- **More processing may also let per-trial statistics count for more.** One example is how a target pixel covaries with its neighbours in the window.
- **The earlier plan did not match this.** Repeating every branch's dilation list (`gpu_bench extra_blocks`) doubles the temporal reach (254 → 508 frames per side, window 718 → about 1,226 frames) and adds nothing after the fusion.

**Design (`ModelConfig.fuse_blocks`, `branch_mlp`; `--fuse_blocks`, `--branch_mlp`):**
- **Pointwise residual blocks**, x + α · W2(GELU(W1 x)), all 1×1×1, with W1 widening to 2× the channels.
  - α starts at 0 (ReZero, like the existing blocks), so a checkpoint without these blocks warm-starts exactly.
  - The arm therefore starts from v6r like the others.
- **`fuse_blocks` N** adds N blocks after the two fusion layers.
  - They must be pointwise: any spatial or temporal mixing after the fusion would let an output see its hidden frames through a neighbour's features.
  - They run on the loss region only.
- **`branch_mlp` K** adds K blocks after every dilated block of every branch (causal and half-plane): more nonlinear stages on the same receptive field.
- **Tested:** the blind spot (slab and box) and the reach are unchanged, the warm start is exact, and region and full outputs agree.

**Batch, all from v6r with the S4 recipe** (see "Selection, evaluation and stats for the next training" and the fine-tuning recommendation):

| arm | difference |
|---|---|
| control | none |
| second seed | `--seed 1`: the seed spread that the scaling rule needs |
| low-count | `--photon_gain 1,4 --silent_trial 0.2` |
| edge | `--edge_features` |
| deep | `--fuse_blocks 4 --branch_mlp 1`: 10 pointwise layers after the combination instead of 2, and a nonlinear stage after each dilated block; same reach |

- **Fine-tuning:** every arm keeps steps every 100 (`--keep_every 100`). The shipped model is WiSE-FT 0.5, made from the soup of fine-tuning steps 750–1700 with step 0 (`slap2-f0 average`), and the evaluation scores both.
- **Evaluation** scores all arms' checkpoints on shared windows, with kinds real, sim, free, fast, freedim and fastdim. `tools/edge_windows.py` runs on every arm.

## Source detection with the network baseline: results (2026-11-22)

The three changes queued on 2026-11-20 are now options in GIAnT-Python, all off by default: [GIAnT-Python#16](https://github.com/AllenNeuralDynamics/GIAnT-Python/pull/16) (against `dev`).
- **Code:** a port of SiLo's per-trial localization (`loadAndProcessTrialAsync`, `localizeSources_vIM`, `getActImPeaks`) in `giant_python.extraction.raster`, with the options on top. GIAnT-MATLAB is unchanged.
- **Agreement with GIAnT-MATLAB main (9695d27):** with the v9 baseline, the summary image's correlation is 1.00000000, and seeds at threshold 8 are identical.
- **Options:**
  - `surround=False`;
  - `null="bootstrap"`: a per-brightness parametric bootstrap, replacing the sign-flip estimate of GIAnT-MATLAB#42;
  - `variance_floor=False`;
  - `score="soft_threshold"`: max(0, u − 2)², with u in robust SDs.
- **Not tested on the integration capsule:** capsule 1081753 runs MATLAB SILo.

**Tests:**
- **Simulations with ground truth** (v9 fine-tuned baselines predicted from each movie):
  - 24 low-count trials (`simpz`, `fastpz`; 780125, 803121, 878030 and 885233 as templates; 912 sources);
  - the 8 earlier locsims trials (304 sources).
- **Metrics on simulations:**
  - threshold-free AP over all 3×3 maxima;
  - the best F1 of `get_act_im_peaks` seeds over thresholds.
- **780125, trials 1–4:** validated sources found and failed sources hit among the top N and 2N candidates (N = validated count: 182 on Path 1, 135 on Path 2; failed sources: 3 and 43).

**All configurations, before the review fixes (33cf5b5):**

| configuration | low-count AP (− net, 95%) | low-count seed F1 (threshold) | locsims seed F1 | 780125 Path 2, top 2N: validated / failed |
|---|---|---|---|---|
| moving median (today) | 0.768 (−0.009 [−0.029, +0.010]) | 0.794 (5) | 0.789 | 74 / 37 |
| net | 0.776 | 0.811 (8) | 0.810 | 92 / 18 |
| net, no surround | 0.779 (+0.003 [−0.003, +0.010]) | 0.816 (10) | 0.819 | 93 / 16 |
| net, bootstrap | 0.785 (+0.009 [+0.003, +0.016]) | 0.816 (8) | 0.817 | 92 / 11 |
| net, no surround, bootstrap | 0.784 (+0.008 [−0.000, +0.016]) | 0.822 (8) | 0.826 | 93 / 11 |
| net, bootstrap, no floor | 0.780 (+0.003 [−0.011, +0.016]) | 0.805 (8) | 0.817 | 93 / 10 |
| net, soft threshold 2 | 0.782 (+0.006 [−0.001, +0.014]) | 0.791 (16) | 0.811 | 93 / 19 |
| net, all three | 0.793 (+0.017 [+0.006, +0.030]) | 0.784 (20) | 0.794 | 97 / 9 |
| true baseline | 0.799 (+0.024 [+0.013, +0.038]) | 0.860 (12) | 0.862 | |

**After GIAnT-Python#16's review fixes (78255a3).** They change the bootstrap's null: per-pixel variance next to bright pixels, and lag correlations that skip discarded frames. The configurations that matter were rerun:

| configuration | low-count AP (− net, 95%) | low-count seed F1 (threshold) | locsims seed F1 (threshold) | 780125 Path 2, top 2N: validated / failed |
|---|---|---|---|---|
| net | 0.776 | 0.811 (8) | 0.808 (8) | 92 / 18 |
| net, no surround | 0.779 (+0.003 [−0.003, +0.010]) | 0.818 (8) | 0.821 (6) | 93 / 16 |
| net, bootstrap | 0.782 (+0.006 [+0.001, +0.013]) | 0.822 (8) | 0.820 (8) | 92 / 11 |
| **net, no surround, bootstrap** | 0.784 (+0.008 [−0.001, +0.016]) | 0.819 (8) | **0.831 (8)** | **94 / 11** |

**What to turn on**, with the network baseline: `surround=False` with `null="bootstrap"`, keeping the floor, at `peak_th` 8.
- **The bootstrap does most of the work.** It has the only significant AP gain, and on 780125 it cuts the failed sources among Path 2's top candidates: 11 against 18 in the top 2N.
- **No surround adds a little:**
  - locsims seeds: 0.831 against 0.820;
  - 780125 Path 1: 121 against 117 validated in the top 2N;
  - on the low-count set it is level (0.819 against 0.822), and it is faster.
- **Threshold:** 8 is the best on all simulations. On 780125, the network baseline without options at 8 is the comparator:
  - at 8 the combination gives 16–33% more seeds;
  - at 10 it finds the same validated sources (Path 1: 134 against 132; Path 2: 97 against 95).
- **Cost:** localization takes about twice as long, because each trial also scores one noise movie.
- **Not** `variance_floor=False`: no gain over the bootstrap with the floor.
- **Not** the soft threshold:
  - it ranks candidates better, but its seeds are worse at every threshold;
  - it needs `peak_th` of about 16–20;
  - with the moving median it also does not help on real data (780125 Path 2: 76 / 33).
- **The gains are small next to the baseline's:** the true baseline is 0.04–0.05 better in seed F1. Baseline accuracy matters more than the detection statistic.

**Also found:**
- The moving median with the bootstrap and without the floor collapses (locsims AP 0.18), because the moving median is biased low at low counts. `variance_floor=False` now requires an external baseline.
- Once in 24 trials, the port's peak fit hit a LAPACK SVD that did not converge; the same fit succeeds when rerun. Such a fit is now retried with `tr_solver="lsmr"`.

## S4 batch launched; torch.compile slows real training (2026-11-22)

**Training throughput on the L40S** (S4 recipe, 2,668 trials; 200-step timing runs with the loader-wait log of #9 and the profiler of #10):

| | per step (2 windows) | GPU memory |
|---|---|---|
| compiled (default since 4d3f593) | 4.3 s | 19.3 GB |
| `--no_compile` | 1.5 s | 22.7 GB |
| deep, compiled | 7.9 s | 40.5 GB |
| deep, `--no_compile`, no checkpointing | out of memory (43.7 of 44.4 GB) | |

- **The GPU is not the limit.** Its kernels take about 0.9 s per step, as the benchmark found. Compiled training adds about 3.4 s of CPU overhead per step.
  - **Not recompiling:** `--compile_log` shows 5 recompilations at step 1 (grad mode after validation) and none later.
  - **Likely cause:** the model is split into many small compiled graphs (graph breaks at `slice.indices` in `model.parts`), each with its own runtime overhead. The benchmark used one fixed input and did not show this.
- **Not the data either:** with compilation, the loaders never kept training waiting, at 4, 8 or 12 workers or with 32 or 256 trials cached per worker. Uncompiled, they wait for about 20% of each interval: with 2,668 trials, most windows rebuild a template.
- **Possible speed-ups for later:**
  - remove the graph breaks and compile again;
  - shard trials across loader workers, so each worker's cache holds its own trials.

**The batch (five arms, from v6r, S4 recipe, all `--no_compile`):** control, `--seed 1`, low-count (`--photon_gain 1,4 --silent_trial 0.2`), edge (`--edge_features`) and deep (`--fuse_blocks 4 --branch_mlp 1`).
- **Deep arm:** it runs with activation checkpointing, because without it it does not fit in memory.
- **Data:** phase 1's training and validation sessions, all 23 phase-2 sessions, the stats overlay, and the trial filter (34 trials left out).
- **Test mice:** their data assets are not attached to training runs.

## S4 results: held-out evaluation (2026-11-23)

**Runs:**
- **Training:** all five arms completed 3,000 pretraining and 1,700 fine-tuning steps, in 5.3 h each (deep 7.2 h). Training ran at 1.65 s per step, with 3% data wait; validation took about as long as training.
- **Evaluation:** the 8 held-out sessions, 96 windows per kind, on identical windows in every run.
- **Checkpoints per arm:**
  - the pretraining pick (`_pre`, fine-tuning step 0);
  - the fine-tuned best (`_ft`);
  - the soup of fine-tuning steps 800–1700 (`_soup`);
  - the WiSE-FT 0.5 blend of `_pre` and the soup (`_wise`), made with `evaluate --ckpt name=avg:...` (#13).
- **Baseline:** S3's checkpoints, scored in the control's run.
- **Analysis:** `tools/s4_eval.py`.

**Balanced score on the test mice**, % against the reference (real: mean image; simulated: oracle; lower is better):

| checkpoint | real | fast | free | freedim | fastdim | sim |
|---|---|---|---|---|---|---|
| S3_ft | −3.54 | +30.3 | −21.6 | +1.6 | +35.0 | +70.8 |
| ctrl_pre | −3.34 | +26.1 | −16.7 | +1.6 | +37.4 | +64.0 |
| ctrl_ft | −3.48 | +28.3 | −9.5 | +6.4 | +39.0 | +66.5 |
| ctrl_wise | −3.45 | +28.1 | −21.6 | −6.7 | +35.8 | +67.6 |
| seed1_wise | −3.46 | +27.5 | −22.5 | −6.1 | +35.1 | +67.1 |
| lowcount_wise | −3.35 | +35.6 | −20.8 | −15.0 | +35.2 | +77.7 |
| edge_wise | −3.44 | +29.0 | −22.4 | −7.6 | +36.3 | +68.8 |
| deep_wise | −3.45 | +27.9 | −21.6 | −6.9 | +35.7 | +67.3 |

**Findings** (paired differences, points, with 95% intervals over mice and windows):
- **Ship the WiSE-FT blend.**
  - Against the fine-tuned best (control), it keeps the real score (+0.03 [−0.18, +0.30]) and fast (−0.2 [−2.4, +2.7]).
  - It is much better in activity-free simulations: free −12.1 [−23.8, −3.6], freedim −13.1 [−27.1, −4.4].
  - The soup alone costs fast (+4.4 [+0.3, +9.5]).
  - The new selection (real plus 0.1 × fast) already keeps fine-tuning's cost on fast at 2.2 points, against 5–7 in S0–S3.
- **Seed spread is small for the blend:** seed1 − control is real −0.01 [−0.12, +0.10] and fast −0.6 [−3.6, +2.1]. Picked fine-tuning checkpoints vary much more (free −9.0).
- **Twice the mice did not move the scores.**
  - S4 (18 training mice) against S3 (9): real +0.05 [−0.42, +0.39] and fast −2.0 [−13.5, +8.5] for the fine-tuned best.
  - The blend against S3's fine-tuned best: real +0.09 [−0.18, +0.38], freedim −8.3 [−18.9, +2.2].
  - The real score sits at about 3.5% below the mean image's error in every arm.
- **Low-count arm:**
  - It lowers the bias in dim activity-free simulations, but does not remove it: freedim −8.3 [−13.0, −4.9]. Per mouse in freedim, support and background, it goes from 6.9 and 6.1% to 6.0 and 4.7% (878030), and from 4.4 and 4.9% to 4.2 and 3.6% (876767).
  - It costs fast +7.5 [+3.5, +11.9] and sim +10.1 [+5.1, +15.4].
  - Real stays within noise: +0.10 [−0.07, +0.55].
  - Its fine-tuning picked step 0. **Not adopted as it is;** a milder gain range would be the next try.
- **Edge arm:** the held-out windows lie mostly mid-trial, so it differs little there: fast +0.9 [+0.1, +2.2], free −0.8 [−1.1, −0.4]. Its trial-edge effect is being measured with `tools/edge_windows.py`.
- **Deep arm: inconclusive.**
  - Its new pointwise blocks never switched on. Their ReZero scales stayed at about 0.001 (after the fusion) and 0.004 (in the branches), against about 0.1 for the dilated blocks. So it scored like the control (fast −0.18 [−0.25, −0.12]).
  - Warm-starting with zero scales and the fine-tuning learning rate lets the new blocks drift around 0.
  - A real test needs nonzero initial scales (e.g. 0.1, like the trained blocks) or a higher learning rate for the new parameters.
- **The low baseline bias in activity-free simulations remains in every model:**
  - +2 to +5% at normal photon counts, +3 to +10% at dim ones (support and background);
  - largest in 878030, 776270 and 876767.

## Edge features (S4): the trial-edge effect stays (2026-11-23)

**Question.** Does the S4 edge arm (`--edge_features`, recommended in "Edge bias: where it comes from, and an arm to train") remove the baseline's rise at trial edges? The target was under 1% at footprint support in a trial's last 16 frames.

**Checkpoints.** The S4 control and edge arms: same recipe, both stages from v6r, `--edge_frac 0.5` in both stages, current low-count draw (no `--pz_legacy`), uncompiled. For each arm:
- pre: the pretraining pick (fine-tuning's step 0);
- best: fine-tuning's `best.pt` (step 300);
- wise: the shipped WiSE-FT 0.5 (step 0 with the soup of steps 800–1700).

Checkpoints store the validation window settings, so they show `edge_frac 0.0`. Training used 0.5 (`wcfg_train`, and the launch arguments).

**Method.** As in the 2026-11-22 section: `tools/edge_windows.py`, 48 draws of fastpz (current draw) on the four viewer trials as templates, the same draws for all six checkpoints. Edge − whole, in % of the true baseline, ± SE over draws; differences between arms are paired by draw.

**Result 1: the end effect is unchanged.** Support, end, by frames from the edge:

| | 0–4 | 4–8 | 8–16 | 16–32 | 32–64 | 64–128 |
|---|---|---|---|---|---|---|
| control, pre | +2.8 ± 0.4 | +2.7 ± 0.4 | +1.9 ± 0.4 | +0.2 ± 0.2 | +0.2 ± 0.2 | +0.2 ± 0.1 |
| edge, pre | +2.5 ± 0.4 | +2.6 ± 0.4 | +1.7 ± 0.3 | +0.1 ± 0.2 | +0.1 ± 0.2 | +0.1 ± 0.1 |
| control, best | +3.7 ± 0.4 | +3.7 ± 0.4 | +2.5 ± 0.3 | +0.6 ± 0.2 | +0.3 ± 0.1 | +0.2 ± 0.1 |
| edge, best | +3.6 ± 0.4 | +3.7 ± 0.4 | +2.8 ± 0.3 | +1.0 ± 0.2 | +0.7 ± 0.1 | +0.6 ± 0.1 |
| control, wise | +2.7 ± 0.4 | +2.7 ± 0.4 | +1.7 ± 0.3 | −0.1 ± 0.2 | −0.1 ± 0.1 | +0.1 ± 0.1 |
| edge, wise | +2.3 ± 0.4 | +2.4 ± 0.4 | +1.3 ± 0.3 | −0.3 ± 0.2 | −0.3 ± 0.2 | −0.1 ± 0.1 |

The first 16 frames pooled, and edge − control on the same draws:

| first 16 frames | support, end | support, start | background, end | background, start |
|---|---|---|---|---|
| control, pre | +2.1 ± 0.4 | +1.1 ± 0.3 | +1.4 ± 0.2 | +1.5 ± 0.1 |
| edge, pre | +2.0 ± 0.3 | +1.5 ± 0.3 | +1.1 ± 0.2 | +1.7 ± 0.1 |
| edge − control, pre | −0.19 ± 0.04 | +0.45 ± 0.03 | −0.33 ± 0.02 | +0.22 ± 0.02 |
| control, best | +2.9 ± 0.3 | +0.2 ± 0.2 | +1.6 ± 0.2 | +0.6 ± 0.1 |
| edge, best | +3.0 ± 0.3 | −0.6 ± 0.2 | +1.6 ± 0.2 | −0.5 ± 0.1 |
| edge − control, best | +0.12 ± 0.04 | −0.75 ± 0.04 | +0.07 ± 0.03 | −1.09 ± 0.03 |
| control, wise | +2.0 ± 0.4 | +0.4 ± 0.2 | +1.0 ± 0.2 | +0.9 ± 0.1 |
| edge, wise | +1.7 ± 0.3 | +0.4 ± 0.2 | +0.5 ± 0.2 | +0.7 ± 0.1 |
| edge − control, wise | −0.32 ± 0.04 | +0.01 ± 0.03 | −0.45 ± 0.03 | −0.18 ± 0.02 |

- **No checkpoint meets the target.** The best is edge wise, at +1.7 ± 0.3% at support in the last 16 frames, 0.3 points below its control.
- **The arm's changes are small and mixed.**
  - At the end it gains 0.2–0.45 points in pre and wise, and nothing in best.
  - At the start, edge best overshoots: −0.6% at support and −0.5% in background, where its control is +0.2 and +0.6.
- **Fine-tuning raises the end effect, and WiSE takes it back.** Control: +2.1 (pre), +2.9 (best), +2.0 (wise) at support. The edge arm follows the same pattern.
- **About the size v9 had on the legacy draw.** v9 fine-tuned, 2026-11-22: +3.7 / +3.6 / +3.2 at support, end, in the 0–4 / 4–8 / 8–16 frame bins; control best here: +3.7 / +3.7 / +2.5. The new low-count draw does not change it.
- **Away from edges the arm changes little.** The mid-window bias against the truth differs by +0.03 to +0.25 points in background and −0.05 to +0.16 at support (SE 0.01–0.05). At true trial ends (unpaired, against the truth) edge − control is −0.1 to −0.2 at support.

**Result 2: the edge features removed the part they targeted, and only that.** Path swaps, support, end, first 8 frames:

| | future trunk branch | window statistics | same-frame context | base (window-mean path) |
|---|---|---|---|---|
| control, pre / best / wise | +2.0 / +3.0 / +1.9 | +0.5 / +0.4 / +0.4 | +0.3 / +0.2 / +0.3 | 0.0 |
| edge, pre / best / wise | +2.1 / +2.6 / +2.1 | 0.0 / +0.5 / −0.1 | +0.2 / +0.2 / +0.2 | 0.0 |

- **The window statistics' share goes to zero** in edge pre and wise. That is what the per-side statistics were for.
- **The future trunk branch's share stays at 2–3 points,** as in v9 (2.9). The edge-gated corrections could cancel it (their gate is 1 at an end), but training did not make them do so.

**Result 3: real trials agree** (`tools/edge_pieces.py`, the five viewer trials, 512-frame pieces). Piece − whole, % of the whole trial's baseline, ± SE over trials. Support comes from 4 trials, because 847983's export has no support mask; background comes from all 5. Support, end of a piece:

| | 0–8 | 8–16 | 16–32 | 32–64 | 64–128 | 128–256 |
|---|---|---|---|---|---|---|
| v9 fine-tuned | +4.6 ± 2.0 | +4.0 ± 1.9 | +2.4 ± 1.2 | +1.6 ± 0.8 | +0.6 ± 0.2 | +0.1 ± 0.1 |
| control, best | +3.6 ± 0.7 | +2.7 ± 0.8 | +0.9 ± 0.5 | +0.5 ± 0.3 | +0.3 ± 0.1 | +0.1 ± 0.1 |
| edge, best | +3.8 ± 0.7 | +3.1 ± 0.7 | +1.4 ± 0.4 | +1.0 ± 0.2 | +0.7 ± 0.1 | +0.2 ± 0.1 |
| control, wise | +2.8 ± 0.5 | +1.9 ± 0.6 | +0.2 ± 0.4 | +0.1 ± 0.2 | +0.2 ± 0.1 | 0.0 ± 0.1 |
| edge, wise | +2.4 ± 0.6 | +1.7 ± 0.5 | +0.1 ± 0.3 | 0.0 ± 0.1 | +0.1 ± 0.1 | −0.1 ± 0.1 |

| first 16 frames | support, end | support, start | background, end | background, start |
|---|---|---|---|---|
| v9 fine-tuned | +4.3 ± 2.0 | +0.5 ± 0.5 | +2.1 ± 0.8 | +0.9 ± 0.2 |
| control, best | +3.1 ± 0.8 | +0.4 ± 0.7 | +1.5 ± 0.4 | +0.3 ± 0.3 |
| edge, best | +3.5 ± 0.7 | −0.3 ± 0.7 | +1.5 ± 0.3 | −0.8 ± 0.3 |
| edge − control, best | +0.32 ± 0.09 | −0.72 ± 0.07 | +0.03 ± 0.05 | −1.16 ± 0.05 |
| control, wise | +2.4 ± 0.6 | +0.7 ± 0.6 | +0.8 ± 0.3 | +0.6 ± 0.3 |
| edge, wise | +2.1 ± 0.5 | +0.8 ± 0.6 | +0.3 ± 0.3 | +0.3 ± 0.2 |
| edge − control, wise | −0.29 ± 0.02 | +0.13 ± 0.06 | −0.50 ± 0.06 | −0.28 ± 0.05 |

- **v9 fine-tuned reproduces the v9 section's table** (+4.6 / +4.0 / +2.4 / +1.6 / +0.6 / +0.1), so these runs are comparable with the earlier ones.
- **The edge arm gains as much as in the simulations.** With WiSE it is 0.3 points lower at the support end and 0.5 in background; with best.pt there is nothing at the end and an overshoot at the start (−0.7 at support, −1.2 in background).
- **No checkpoint is under 1% at support.** The shipped control (wise) is at +2.4 ± 0.6, the edge arm's wise at +2.1 ± 0.5.
- **S4 is lower than v9 on real trials** (control wise +2.4 against +4.3), mostly on 878030: v9 +9.7, S4 +3.4 to +5.1 (first 16 frames). In simulations, S4 control best is about where v9 was in the 2026-11-22 section (legacy draw, other draws), so the difference shows mainly on real data.

**Conclusions.**
- **The edge arm does not fix the edge bias.** With WiSE it takes 0.3 points off at support and 0.5 in background, the same in simulations and on real trials; with best.pt nothing at the end. All checkpoints miss the target by 1–2.5 points.
- **Keep or drop the arm on the held-out evaluation, not on edges.** Its edge gain is small. Its best.pt overshoots at trial starts by 0.7–1.2 points (WiSE does not), which counts against shipping a best.pt of this arm.
- **What remains is the future trunk branch's share** (2–3 points at support). The edge features do not address it, and in full training the edge-gated corrections, which could cancel it, did not learn to. That is with edge windows at 0.5 in both stages, so the training signal was there.

**Next.**
1. **Does the loss see it?** `edge_windows.py` now has a loss-weighted class (`lw`: all valid pixels, weighted 1 / (gain × mean image + 1) in counts, with training's floor of 1e-3 × scale on the mean image, as `train._ref_var` weighs them). Run it on windows placed as in training (`--support_frac 0`); this was not run yet (about 12 min on a free GPU).
   - If lw's paired end effect is about 0, the network does what its loss asks. The footprint-pixel effect is then the answer under that weighting given one-sided information, and no architecture change will remove it. Handle edges downstream, or change the objective.
   - If lw is clearly positive, the network falls short of its own optimum at edges. A loss weight on the frames near an edge is then the next arm to try.
2. **Until then:** for the shipped baseline (control wise), the last ~0.2 s of a trial is 2–2.5% too high at source pixels and up to 1% in background; the first 0.2 s is within 1%.

**Tools.**
- `edge_windows.py`: the `lw` class, with the other classes computed as before.
- `edge_pieces.py`: saves after every trial and checkpoint, and `--resume` runs only what is missing. On the local 4060 Ti a checkpoint takes 4–27 min per viewer trial (803121's scattered pixels need many tiles), and the results used to be saved only at the end.

## Training data audit, and per-trial features for the next version (2026-11-24)

**Audit of what S4 trained on** (`sessions/export_phase1.csv`, `export_phase2.csv`, the S4 logs):
- **Data:**
  - 32 training sessions from 18 mice (about 15 h of path-time), all exported at 15 min per session;
  - 4 validation and 4 test mice, one session each;
  - 2,906 trial files after the trial filter (#5), which left out 34 trials (780125_2025-03-18 path 1: 20; 867430_2026-06-16 path 2: 14) and one 878030 trial without usable noise statistics.
- **The rules hold:**
  - every session is iGluSnFR4f multi-ROI and from 2025 or later;
  - no held-out mouse has a training session;
  - the only mice never exported are those excluded for integration scans or indicator testing (880917, 880918, 890920, 890921).
- **Session-list fixes:**
  - `slap2_iglusnfr4f_multiroi.csv` now records the role and exported length of all 40 exported sessions (before: 4);
  - one acquisition style read `continuous,`.
- **Reserve:** 100 iGluSnFR4f multi-ROI sessions are unexported. 51 belong to training mice; 34 belong to held-out mice (19 validation, 15 test), so they cannot be used for training; and 15 belong to the four excluded mice.

**The targets come from GIAnT 9695d27.** GIAnT-MATLAB changes merged since then:

| PR | change | effect on the training data |
|---|---|---|
| #52 | invalid SLAP2 samples left out of extraction frames | corrects the fitted activity of edge sources that reached 1e4–1e7 counts (seen on 803121 and 804730 path 2); the sources stay (803121: 94 and 113 sources, as before). Training masks these pixels (`stats.unfit`, #1's growth rule), but the masks may not catch every case |
| #50 | removes sources faster than the indicator (SLAP2 cutoff 0.2) | changes the activity, and so the target, wherever such sources were fitted. In #50's 180 s integration runs, WMF seeding as in the exports removed 77 and 108 of 236 and 219 sources on 780125's two paths (57 and 182 of 326 and 353 with `getActImPeaks`); fewer in 803121, 878030 and 885233. The 900 s exports were not measured |
| #55 | annotation trial chosen by movie length, not file size | the exports wrote HDF5 movies, so some paths may have annotated ROIs on a shorter or noisier trial |
| #48 | SLAP2 peak thresholds of 3 by default | none: the exports set the WMF threshold to 3 explicitly; only sessions with fewer than 4 trials differ |
| #51, #54 | SILo localization memory | none (identical outputs); exports no longer need hand-tuned `--n_workers` |

**Per-trial features for the next version (the user's plan, 2026-11-24):**
- **The features.** Give the network, at every pixel:
  - the mean image (already an input);
  - the standard deviation at the slow timescale (the baseline window) and at the fast timescale (indicator dynamics);
  - the skewness at the fast timescale;
  - possibly each pixel's weights on the trial's top 3 SVD components.
- **Where they come from.** They can be computed during alignment from the registered movie, so they do not depend on GIAnT's fits. They are also useful QC data.
- **Overlap with the trial stats.** The trial stats (`stats.trial_stats`) hold per-pixel variance maps of the residual (movie − activity) for 8- and 64-frame means (`var8_res`, `var64_res`). `skew` and `F64` are single trial-level values over background pixels, and `skew` is of single frames. So the per-pixel fast skewness, the slow and fast standard deviations of the movie, and the SVD weights would be new maps, independent of GIAnT's fits.
- **Fit with the blind spot.** Whole-trial statistics can include a pixel's own hidden frames. The existing whole-trial maps (mean image, variance) are used the same way, and their leak is negligible at trial length. That needs checking for the fast-timescale skewness and the SVD weights, which weight sparse events more.
- **A session-level activity map (the user, 2026-11-24; from the trial-end bias work).** This is planned for the same architecture update.
  - **Why:** the mid-trial low bias is the network subtracting activity it cannot see. Below about 1 photon per frame an event is no bigger than photon noise, so one trial's window cannot show whether a pixel is active. The network then subtracts the activity it expects for a pixel of that brightness.
  - **Measured:**
    - simulations: 4–11% low in dim mice, 1–3% in bright ones;
    - real background of 878030: about 7% below the mean image;
    - the S4 control's training-like windows, loss-weighted: −3.9% mid-trial (background −3.3%, footprints +0.5%).
  - **The map:** per pixel, pooled over all trials of the session, for example the event rate or the variance excess over photon noise. Pooled over thousands of frames, even sub-photon activity shows which pixels are ever active.
  - **Leak check:** the map includes the output frames' own activity, though over a session their share is far smaller than in the whole-trial maps the network already takes. Train with and without the hidden trial's contribution and compare event leakage.
  - **Data side:** a per-session pass in the export or stats to compute and store the map, and a matching map for the simulator's virtual trials.
  - **Meanwhile:** the trial-end bias session is testing a bias term in the loss and activity-free trials alone (`--silent_trial`); its results go in its own plan.md PR.

**Proposed next step:** one re-export with GIAnT main, writing the new per-trial maps too. That gives one pass for both.
- **Quantify first:** re-export 3–4 diverse sessions (e.g. 780125, 803121, 804730, 885233) and compare their activity and targets with the current exports.
- **Cost:** a full re-export of the 40 sessions is about 5–7 h each on the data capsule.

**Decision (the user, 2026-11-24): no re-export yet.**
- **The leak is negligible.** The skewness and SVD maps would come from the aligned movie. Training targets the activity-subtracted movie and sees only a window of it, never the whole time series, so what these statistics reveal about a pixel's hidden frames is minuscule.
- **GIAnT changes.** Of the changes merged since 9695d27, only the fast-source filter (#50) matters for the targets, and it may be fine as it is. The training-data viewer (below) is for judging that on the exported trials themselves.

**Training-data viewer** (`slap2-f0 view`, README "Viewing the training data and baselines"). It shows any exported trial frame by frame, with the same zoom, playback and pixel traces as the baseline viewer:
- **Panels:**
  - the registered movie;
  - GIAnT's fit (its activity);
  - the training target, movie − activity;
  - the target minus its trial mean, which shows what changes over time: noise, slow drift, and any activity GIAnT left in.
- **Loss mask.** The target panels can blank what training's loss ignores:
  - labeled pixels outside every footprint;
  - GIAnT fit artifacts, by `stats.unfit_pixels`;
  - the first and last 2 s of the trial;
  - discarded frames.
  On 804730 path 2 trial 27, the artifact mask matches the one training computes from its stats, pixel for pixel. Trial 33 of that path shows the #52 artifacts: up to 1.5 × 10⁵ counts of activity at the field's edge, where the movie has no data (148 pixels, all masked).
- **QC and trial status.** Each trial shows its calibration QC (peak r, gain, blur, event residual, sources, events) and whether training uses it: training, validation, test mouse, or left out by the trial filter, with the reason.
- **Sources:**
  - `--codeocean` lists the 40 export assets (3,265 trials, 34 left out) and downloads trials on demand, at about 60 MB/s, to a cache on D: (`--cache_dir`, 50 GB by default, least recently used trials deleted first);
  - a local export folder works as well.
  A trial takes 13–18 s to open, download included. The session's next trial loads in the background, so stepping through a session takes about 0.2 s per trial.

## Activity in the training targets: GIAnT over-estimates found events, the exporter's gain was a regression artifact (2026-11-24)

This replaces the section merged in #20 ("Activity under-fit in the training targets: re-export after a GIAnT fix"). That section said GIAnT under-fits and that the re-export should use gain 1 alone. A closer look found otherwise. The revised plan, approved by the user on 2026-11-24, is in [GIAnT-MATLAB#56](https://github.com/AllenNeuralDynamics/GIAnT-MATLAB/issues/56); the integration tests that follow from it are in [slap2-dev#64](https://github.com/AllenNeuralDynamics/slap2-dev/issues/64).

**GIAnT's activity estimate is nonlinear, not shrunk.** A ground-truth refit test on saved extraction subproblems of 803121 (path 2 trial 1: 45 subproblems, 47 sources, 2,990 events) takes GIAnT's fit as the truth, draws new data from it under the loss's own noise model with the real sampling pattern, and fits again.
- **Found events come out about 30% too large:** 1.27–1.34 × the truth below 4 units at the peak pixel, 1.15 at 4–8 units, 0.95 above 8 (units: movie counts / 25).
- **Events below a detection threshold** (about 1–2 units) **are dropped whole.** With the true events halved, 36–55% of those below 4 units are found; quartered, 2–8%.
- **Whether a session looks over- or under-subtracted** depends on how its events sit relative to that threshold.
- F0 comes out 3.5–5.6% high in the same test. The cause is not identified.

**Cause and fix of the over-estimate.** GIAnT's final "debias" refit of the traces minimises Σ (Z − T)² / (F·(T + 1)), so the model's own predicted variance sits in the denominator.
- A larger model raises that variance and lowers the loss. During the L1 fits the penalty outweighs this; in the debias refit, which has no penalty, nothing does.
- Holding the variance fixed in that one refit brings recovery to 0.99 (0.94–1.04) in the same test. This is GIAnT change A in #56.
- It changes `dF_denoised`, `events` and `SNR`. The source list, F0 and `dF_ls` stay the same.
- Holding the variance fixed in every trace fit instead collapses detection: λ = 0.9 was tuned with the upward pull in place.

**The exporter's gain was a regression artifact.** `exportF0TrainingData.m` multiplied GIAnT's activity by `activityGain`: the least-squares slope of the movie on the activity (flux in a 4 px disk), clamped to 0.5–1.5.
- Over 3,125 trials above the clamp it tracks the fit's correlation (r = 0.87 with `peakR`), not the scan (r = 0.10 with lines per cycle).
- In every group of trials its median equals the median disk correlation to within 0.05. It is never above 1; the median is 0.63.
- A slope equal to the correlation is what least squares gives for two signals of equal variance that agree imperfectly. It measures agreement, not scale, and it removed about half of GIAnT's activity.
- Part of it did offset the 30% over-estimate (1/1.3 = 0.77). So gain 1 alone would over-subtract found events until change A is in.
- **With the gain removed,** and events picked on the movie 3–5 px from each source, activity / movie event amplitude is:
  - 776266_2025-01-09 path 1 trial 1: 1.69 at ≤ 1.5 px and 1.00 at 1.5–2.5 px;
  - 804730_2025-07-25 path 2 trial 27: 1.30 and 1.07.

  Neither the core's noise nor the activity's noise drives that selection, but it favours spatially broad events.
- **The time mapping is fine.** With the same selection, movie and activity have the same time course.

**Claims of the #20 section that do not hold:**
- *"GIAnT's fit alone removes 77–86%" at the user's ROI.* The events were picked on the measured pixels or on the activity. Each choice biases the comparison, in opposite directions.
- *"Footprints are narrower than the events in the 80 Hz movie."* This is seen only in the export, not established in GIAnT's own data (candidate D below).
- *"804730 over-fits."* The large ratios came from #52's fit artifacts and from the event selection. With the safe selection the core ratio is 1.30.
- *"Events below the debias threshold (S < 0.1) are dropped."* The L1 threshold drops them, upstream of that freeze.
- *"The baseline absorbs part of the activity."* The evidence is mixed. In 803121's fits the baseline takes 0–1% of strong sources' events, and about 22% of weak sources' events within 6 px. Those events are spatially broad, which is what the surround predictors exist to absorb.

**Decisions (the user, 2026-11-24):**
- the plan is approved, and change A becomes GIAnT's default (the old behaviour stays reachable through a parameter);
- activity below GIAnT's detection threshold stays in the training targets; λ does not change;
- broad fast transients count as baseline: fast transients that can be predicted from beyond the blind spot belong to F0. GIAnT's activity is subtracted there exactly as elsewhere, and the exporter does nothing special. The user will inspect the pilot's targets in the viewer before the next training run, and decide then whether those cases need anything more;
- validation and the pilot leave out sessions with few synapses, or with other problems that would hamper scientific analysis;
- the full re-export happens only after the pilot is accepted.

**Order:**
1. **GIAnT change A** (fixed variance in the debias refit), after the refit test reproduces the over-estimate on two more sessions (#56).
2. **Exporter** (this repository):
   - the activity is written unscaled (`activityGain` 1); the fitted disk slope is kept as a QC attribute, `activitySlope`;
   - the blur is chosen by shape: the movie-on-activity slope of the core flux (≤ 1.5 px) must equal that of the flux 1.5–3.5 px out;
   - each trial records the selection-safe event ratios (`eventRatioCore`, `eventRatio2px`) in its attributes and in `export_summary.json`, and the viewer shows them.
3. **Pilot re-export** of 4–6 sessions with many synapses, made with GIAnT main plus change A. It is checked in the viewer and with the three event selections (on the activity, on the measured pixels' movie, on the movie 3–5 px away), which should bracket 1 at the core.
4. **Decide from the pilot** whether to take up GIAnT's baseline bias (candidate B, F0 4–6% high) or footprint width (candidate D).
5. **Full re-export.** The per-trial maps of the next network version can be written in the same pass.

**What this means for the models so far.** Every network so far was trained on targets from which only about half of GIAnT's activity was removed. At found events GIAnT's activity is itself about 30% too large, so the two errors partly cancel; where events fall below the threshold, none of their activity is removed. The loss at those pixels pulled the baseline up during events, which the event mask and the activity-subtracted inputs only partly offset. Results on real-data targets (the held-out evaluations) are measured against the same targets, so they need re-running after the re-export.

## Deep arm rerun (S4_deep2): consistent gains on simulations, none measurable on real data (2026-11-24)

**The run.** It is the S4 deep arm (`--fuse_blocks 4 --branch_mlp 1`, same reach) with `--pointwise_init zero_out` (#15). The new pointwise blocks start with their output layer at zero instead of a zero ReZero scale, so they learn (the first deep run's blocks never switched on). The evaluation used the same 8 held-out sessions, sidecars, kinds and 96 windows per mouse as S4; `tools/s4_eval.py` now includes `deep2`.

**Balanced score on the test mice** (% vs the reference; lower is better):

| checkpoint | real | fast | free | sim | fastdim | freedim |
|---|---|---|---|---|---|---|
| ctrl_pre | −3.34 | +26.1 | −16.7 | +64.0 | +37.4 | +1.6 |
| deep2_pre | −3.36 | +24.8 | −18.9 | +62.4 | +36.4 | −4.4 |
| ctrl_wise | −3.45 | +28.1 | −21.6 | +67.6 | +35.8 | −6.7 |
| deep2_wise | −3.48 | +26.0 | −22.9 | +64.6 | +34.4 | −10.5 |
| deep2_ft | −3.59 | +28.7 | −21.8 | +67.9 | +35.8 | −10.1 |

**deep2_wise − ctrl_wise** (points, 95% hierarchical bootstrap):

| real | fast | free | sim | fastdim | freedim |
|---|---|---|---|---|---|
| −0.03 [−0.10, +0.02] | −2.10 [−4.30, −0.11] | −1.25 [−2.38, −0.56] | −2.97 [−6.06, −0.25] | −1.40 [−2.49, −0.27] | −3.84 [−5.09, −2.86] |

- **Simulations: better on every kind.** The gain is already there before fine-tuning (pretrained: fast −1.3, freedim −6.0 points from the table).
- **Fine-tuning costs less simulation accuracy.**
  - deep2_ft − ctrl_ft: free −12.3 [−25.3, −3.2], freedim −16.5 [−32.3, −5.8].
  - WiSE-FT adds little on top: deep2_wise − deep2_ft is free −1.1, freedim −0.4.
  - The extra nonlinear processing seems to let real-data fine-tuning fit without unlearning the simulations.
- **Real data: no measurable difference.** The real targets still hold about half of GIAnT's activity at footprints (see "Activity in the training targets" above), so this comparison may not resolve the difference. Re-run it after the re-export.
- **Cost:** 7.2 h per run against 5.3 h for the control (`--no_compile`, with checkpointing).

**Recommendation:** keep the deep architecture (`--fuse_blocks 4 --branch_mlp 1 --pointwise_init zero_out`) as the candidate for the next version, with the per-trial maps. Confirm it on real data after the re-export. Until then, the delivered model stays ctrl WiSE-FT 0.5.

**Decision (the user, 2026-11-24): use the deep architecture** for new training and the next version; its current weights are deep2 WiSE-FT 0.5. `slap2-f0 train` defaults to it (`--fuse_blocks 4 --branch_mlp 1 --pointwise_init zero_out`, the user's decision, 2026-11-24); `--fuse_blocks 0 --branch_mlp 0` trains the shallow model. A shallow `--init` checkpoint gets the new blocks as identities. Evaluation and prediction use each checkpoint's own config, and old checkpoints, whose configs lack these keys, stay shallow. `docs/figures/network_architecture.svg` (from `tools/architecture_figure.py`) now shows it, with the new pointwise blocks in bold.

## Labeled pixels outside footprints get full loss (2026-11-25)

**Decision (the user, after looking at the training data in the viewer).** "The training target where there is no source should be the movie itself (there is no activity to subtract)." So real windows now weigh labeled pixels outside every footprint 1, like every other valid pixel. This is `WindowConfig.w_unfitted` and `train --w_unfitted`, both defaulting to 1. 0 stays available and reproduces the old runs.

**Why.** GIAnT's activity is exactly zero outside its footprints' support, so the target there is the movie. Weight 0 was chosen because these pixels' residual may hold activity GIAnT did not fit. But it left every bright pixel in the real loss carrying activity, and two biases trace back to that:
- **v4's GFP bias** ("Where v4's GFP bias comes from", v5 section): a network fine-tuned on those windows set the baseline of bright dendrites low even without events.
- **The low baseline at labeled pixels outside the support** in activity-free simulations ("Experiments 1 and 2", 2026-11-21): bias +0.15 to +0.28, and MSE 1.1–2.1× the mean image's, in 776270, 876767 and 878030. Low photon counts explain part of it ("Low photon counts: the baseline sits low"). This rule taught the network that labeled pixels are where activity is.

**What it adds to the loss.** Labeled pixels outside every footprint, fit artifacts left out, measured on 21 trials:
- 9 cached exports of 776266_2025-01-09, 780125_2025-03-18 and 804730_2025-07-25;
- 4 local exports of 780125_2025-03-14;
- 8 pilot trials, one per path of 780125_2025-03-14, 803121_2025-10-29, 804730_2025-07-25 and 885233_2026-10-02.

They are **15.5% of the valid pixels** (median; 2.7–21.8%), so the real loss covers **18.3% more pixels** (median; 2.8–27.9%). GIAnT fit artifacts, the 2 s at each trial end and discarded frames still have no loss. Trials without sources (GFP controls) already weighed every valid pixel 1.

**Runs so far.** S0–S4, and every earlier run with real windows, trained with weight 0. The next full training run uses weight 1. The GPU capsule gets the change when that run is launched.

**Evaluation.** `evaluate --w_unfitted` (default 1) sets the weight for every checkpoint, so checkpoints that trained with 0 (all of them so far) and new ones are scored on the same pixels. `--w_unfitted 0` reproduces evaluations made before; a negative value uses each checkpoint's own.
- **Change meaning** on real windows of sensor sessions: the all-pixel numbers (`mse_*`, `mse8_*`, `bias_*`, `mean_target`), `loss`, `var_loss`, the calibration (`z_mean`, `z_var`, `within_2`, `r8`) and `mix`. `lab_*` becomes finite there; before, it was NaN. Training's `--select mse8` and `--select loss` on real windows change with them.
- **Keep their definition:** `sup_*`, `bg_*` and `sup_leak_*` count the same pixels, and simulated windows weigh every valid pixel 1 either way. So the balanced scores keep theirs too:
  - `tools/s4_eval.py`, `tools/heldout_eval.py` and training's `--select balanced` average support and background;
  - `balanced_free` adds the labeled pixels of the activity-free simulation, which are simulated.
- **Two exceptions:**
  - When a validation set has neither support nor background pixels, both balanced selectors fall back to the all-pixel ratio, which does change.
  - Unchanged definitions give identical numbers only on identical windows. A draw whose loss region has under 5% weighted pixels is drawn again, so the weights can change which windows are scored. On 192 real windows of 804730, none changed.

**Viewer.** `slap2-f0 view --w_unfitted` defaults to 1, so the target panels no longer blank these pixels. The QC line counts them and says whether they are in the loss, and hovering a pixel says so too. `--w_unfitted 0` shows what training up to S4 saw.

## S6: full training on the re-exported data; the real targets are not ground truth; the fine-tuned model is locked in (2026-11-26)

**In short.** The first run on the re-exported data (S6) gives no measurable gain on the real score, which cannot separate the models. Against the real targets the network seemed to leave activity in the baseline at active sources. The user judged the opposite from example traces: the network behaves well, and the targets are overfit there. Ground truth (a GFP control with injected events) agrees: every model's baseline is too low at sources, not too high. On the measures that do not rest on GIAnT's activity fit, the fine-tuned model is the best of the four, and it is locked in as the current model.

**What the run was trained on.**

- **GIAnT change A is in:** the debias refit holds the variance fixed, as GIAnT's default (GIAnT-MATLAB#58, #59; see "Activity in the training targets" above).
- **The exporter writes the activity unscaled** (#25), with the blur chosen by shape and the ring-event QC attributes.
- **Re-export:** a pilot of 5 sessions, then the other 35. Together 40 sessions, 80 session-paths, 3,265 trials and 19.2 h of path-time, with no trial errors.
  - Ring-event QC, medians over the 80 session-paths: activity / movie event amplitude 1.16 at the core (10–90%: 1.02–1.40) and 0.73 at 1.5–2.5 px; movie-on-activity slope 1.00.
- **Labeled pixels outside every footprint weigh 1** (the section above). S6 is the first full run with it.

**The run (S6_full).**

- **Recipe:** the deep architecture (the `train` defaults), pretraining on simulations and 1,700 fine-tuning steps on real and simulated windows, as S4_deep2. 32 sessions for training, 4 for validation (878030, 794237, 834788, 804730), 4 held out (776270, 810196, 829704, 876767), the split of S4. 7.2 h.
- **Pretraining:** best `fast_balanced` 0.499 at step 2,500 (S4_deep2: 0.493 at step 3,000).
- **Fine-tuning:** the selection score ((real + 0.1 × fast) / 1.1) was best at step 0 (0.9312; step 1,700: 0.9327), so the run's `best.pt` is the pretrained model. The real balanced score improved on all four validation sessions (mean 0.9744 → 0.9722); the fast-simulation score got worse (0.499 → 0.538).

**Held-out evaluation.**

Four checkpoints: s6_pre (S6 pretrained, fine-tuning step 0), s6_ft (fine-tuned, step 1,700), s6_wise (their WiSE-FT 0.5 average, the delivery rule so far) and deep2_wise (the current model, trained on the old exports). The same 8 sessions as S4, in their re-exports, 96 windows per session and kind. The windows differ from S4's, so the numbers are not paired with the S4 tables.

**Balanced score on the test mice** (% vs the reference: the mean image for real windows, the oracle for simulated ones; lower is better):

| checkpoint | real | sim | fast | free | fastdim | freedim |
|---|---|---|---|---|---|---|
| s6_pre | −3.30 | +39.4 | +11.7 | −17.8 | +21.8 | −5.9 |
| s6_ft | −3.44 | +57.2 | +21.2 | −26.4 | +26.3 | −18.8 |
| s6_wise | −3.36 | +49.7 | +16.6 | −26.4 | +22.8 | −17.6 |
| deep2_wise | −3.41 | +46.0 | +14.4 | −21.8 | +23.9 | −11.4 |

**Differences** (points, 95% hierarchical bootstrap):

| | real | sim | fast | free | fastdim | freedim |
|---|---|---|---|---|---|---|
| s6_wise − deep2_wise | +0.05 [−0.04, +0.18] | +3.8 [−2.0, +10.7] | +2.2 [−1.6, +6.8] | −4.6 [−8.3, −2.1] | −1.1 [−3.3, +1.6] | −6.2 [−11.8, −2.7] |
| s6_ft − s6_pre | −0.15 [−0.36, +0.08] | +17.7 [+8.4, +28.7] | +9.5 [+5.2, +15.0] | −8.6 [−11.6, −5.0] | +4.6 [+0.8, +9.8] | −12.9 [−16.7, −9.5] |

- **The real score cannot separate the models.** The four are within 0.15 points. For scale: the oracle (the best constant, which knows GIAnT's activity) scores −4.70 and SiLo's own baseline −1.01.
- **The new data change little for the same recipe.** s6_wise against deep2_wise: better on activity-free simulations, not measurably different elsewhere on the test mice. On the validation mice it is worse on simulations with activity (sim +5.8 [+1.6, +12.0], fast +6.4 [+1.7, +11.6]).
- **Fine-tuning on real data** helps on activity-free simulations and costs on simulations with activity, as in every run so far.

**Offsets against the target.**

Target minus baseline as a share of the target, test mice (positive: the baseline is below the target):

| pixels | kind | s6_pre | s6_ft | s6_wise | deep2_wise |
|---|---|---|---|---|---|
| footprints | real | −1.5 | −3.4 | −2.8 | −2.4 |
| footprints | sim | −2.1 | −3.7 | −3.2 | −2.8 |
| labeled, outside footprints | real | +3.4 | +1.8 | +2.8 | +2.9 |
| background | real | +0.5 | −0.6 | −0.4 | +0.1 |
| footprints | free | +3.6 | +2.3 | +2.7 | +3.1 |
| footprints | freedim | +4.8 | +3.1 | +3.6 | +4.2 |

- **Fine-tuning shifts the baseline up by 1.0–1.9% of the target** in every pixel class and kind.
- **Without activity every model is low,** by 2–5%.
- **At footprints with activity the baseline is above the target,** and it follows part of the activity: the slope of (baseline − target) on the activity, 8-frame means, is 0.18–0.23 on real and simulated windows alike (s6_pre 0.18, deep2_wise 0.21, s6_wise 0.22, s6_ft 0.23; the mean image 0.34–0.39).
- **By activity level,** in 12 predicted trials, footprint pixels in thirds by fitted activity: s6_wise is 3.0% and 1.2% below the target in the two less active thirds and 12.9% above it in the most active third, where the mean activity is about 25% of the target. The other models are alike (deep2_wise +3.3 / +1.6 / −12.0, s6_pre +3.9 / +2.3 / −11.1).
- **By source,** of the 8 most active sources in each of 4 held-out trials, 28 of 32 have a baseline more than 5% above the target (median 16%). Sources with large, well-separated events are within 5%. Sources with dense, small events keep a baseline near the mean image.

**These offsets were first read as the network's error:** it would remove only about half of the mean activity at the most active pixels. That reading does not hold (next).

**The targets are not ground truth.**

**The user, after example traces at active sources (2026-11-26):** "From the figures, I think the network's behavior is good. The target derived from SiLO seems to have overfit activity to small fluctuations and shrunk the baseline in the dim sources. We shouldn't interpret these as absolute ground truth when evaluating the network. In the future, we will re-extract training data with activity inferred with the network."

So at footprints the real target (movie − GIAnT's activity) is in doubt. The simulations with activity are in doubt too, though their baseline is known exactly: their activity is GIAnT's fitted activity, small fluctuations included, so they ask the network to do what the targets do.

**What does not rest on the activity fit:**
- a GFP control (no activity), and a copy of it with injected events of known size;
- real labeled pixels outside every footprint, where the target is the movie itself;
- activity-free simulations.

**GFP control with injected events.**

**Method.** 847983 is a GFP session. Its copy has injected events (GIAnT-Python's injection tool, GIAnT-Python#22): 60 sources per path, 1 Hz, sizes 0.25–8 in the tool's units. The test uses trial 1 of both paths, where the copy's registration grid matches the original's within 0.02 px and its frame-wise motion differs by 0.02–0.03 px RMS, so copy − original is the injected activity at every pixel up to that residual (8 px or more from any source, where nothing is injected, it averages 0.00% of the movie), and the original movie is the true baseline plus noise. Each model's baseline comes from `predict-registered` on both movies. About 13,500 valid pixels per path; the first and last 2 s and discarded frames are left out. A source's core is its peak pixel and the valid pixels within 1.5 px.

| | s6_ft | s6_wise | deep2_wise | s6_pre |
|---|---|---|---|---|
| baseline below the movie, original (no activity), all pixels | 2.3% | 2.8% | 2.9% | 3.6% |
| baseline below the truth at the cores, copy | 3.0% | 4.0% | 5.2% | 5.9% |
| share of the injected mean activity removed at the cores (100% is right) | 112% | 118% | 135% | 134% |
| 8-frame error vs the mean image, original, all pixels | −0.25% | +0.11% | +0.18% | +0.83% |
| 8-frame error vs the mean image at the cores, copy | −2.2% | −1.5% | −0.2% | +0.4% |

- **The injected mean activity is 6.9% of the movie at the cores.** A baseline that ignored it would stay where it is on the original. Instead every model's baseline drops: it removes more than the injected activity.
- **The drop is confined to the cores.** Beyond 1.5 px of a source peak, the copy's baseline differs from the original's by at most 0.5% of the movie. For deep2_wise it is 2.8, 2.5, 2.4 and 3.0% below the movie at 1.5–3, 3–5, 5–8 and beyond 8 px, against 2.8–3.1% on the original. At 3–8 px, where almost nothing is injected, it is 0.3–0.5% higher than on the original, for every model.
- **The baseline does not follow the events in time:** the within-source slope of the baseline's change on the injected activity, 8-frame means, is 0.00 for every model.
- **The last row's best possible value is −3.7%** (the original's own mean image as the baseline).
- **Limits:** one session, two trial-paths, 120 sources, and sparse events only. Dense, small activity, where the targets are most in doubt, is not tested.

**The other measures without the activity fit.**

Mean over the 8 evaluated mice (8-frame error vs the reference; lower is better):

| | s6_ft | s6_wise | deep2_wise | s6_pre |
|---|---|---|---|---|
| real, labeled pixels outside footprints, vs the mean image | −5.0% | −3.0% | −2.7% | −2.3% |
| baseline below the movie there | 1.8% | 2.6% | 2.8% | 3.3% |
| activity-free simulations at footprints, vs the oracle | −28.5% | −26.0% | −21.7% | −13.1% |
| baseline below the truth, activity-free simulations, all classes | 2.0% | 2.4% | 2.7% | 3.2% |

- On the real labeled pixels s6_ft is the best model in 8 of 8 mice, by 0.2–8.3 points over deep2_wise. The largest gap is 776270, where the other three are 10% worse than the mean image and s6_ft is 1.4% worse.

**Locked in: S6 fine-tuned.**

**The user asked for this re-evaluation and for a model version to lock in for now. The pick is s6_ft: S6_full, fine-tuning step 1,700** (`finetune/last.pt` of the run). It replaces deep2 WiSE-FT 0.5 as the current weights.

- **For it:** the best of the four on every measure above that does not rest on the activity fit, on ground truth and on real data.
- **Against it:** simulations with activity, where the order is the reverse (s6_pre best, s6_ft worst). They carry GIAnT's fitted activity.
- **Not `best.pt`:** the selection score picked step 0, the pretrained model, which is the worst of the four on these measures.
- **Not the WiSE-FT average.** That rule ("Fine-tuning trade-off", 2026-11-21) weighed the real-data gain against accuracy on simulations with activity. With those simulations in doubt it is not applied here. The same doubt applies to the fine-tuning selection score. Both stay open until there are simulations whose activity does not come from GIAnT's fit.
- **Known error of the locked model:** the baseline is about 2.3% low without activity and about 3% low at sources with sparse events.

**What follows.**

- **Re-extract the training data with activity inferred with the network** (the user's direction). Not designed yet.
- **Every model is low, the pretrained ones most.** A possible reading: the simulations and the real targets hold more activity than the visible events account for, which teaches the network to subtract too much. Fine-tuning on real data reduces it (134% → 112% of the injected activity removed).
- **Judge the next version on ground truth first:** the GFP control with and without injected events, real labeled pixels outside footprints, activity-free simulations. Scores at footprints against the real target, and simulations with activity, are secondary until the re-extraction.
- **Dense activity needs a ground truth:** a GFP copy with dense, small events would give one. Not built.
- **SiLo with the network baseline** (the localization tests) has not been rerun with the locked model.

**Tools.** `tools/s4_eval.py` and `tools/heldout_eval.py` give the tables of the held-out evaluation. The GFP measures are `tools/gfp_check.py` (offsets, share removed, rings) and `tools/gfp_mse.py` (8-frame error); the scores without the activity fit are `tools/trusted_scores.py` (from an evaluation's `eval.csv`).

## Inference speed: streaming engine, pipeline options, decimation test (2026-11-27, #33)

**Before (L40S, stage test pred_780125_s6_ft, 14 trial-paths = 180 s of recording on both paths).** Load 552 s, stats 103 s, network 1047 s, write 75 s: 1778 s, i.e. 9.9 min per recorded minute. The GPU was idle in 45% of the 30-s samples.

**Profile of the reference (4060 Ti, one 512-frame tile of 780125 E1T1DMD1, 94 x 94 window).** 1.88 s per tile; 190 tiles per trial-path.
- Per module: past branch 0.41 s, future branch 0.49, the four half-plane branches 0.60, fusion 0.02, the rest (window statistics and pooled features over the whole window, crops) 0.36.
- Self CUDA time by operation: convolution 26%, in-place adds 22% (the bias after every cuDNN convolution, and the residuals), concatenation 16% (the 96-channel half-plane output over the whole window), GELU 10.5%, copies 6% (rotations, flips), indexing 4%, padding 3%.

The network is memory-bound: three quarters of its time is outside the convolutions. On the L40S it reaches about 4.5 TFLOPS, about 2% of the card's float16 peak.

**What the reference computes twice.**
- Neighbouring tiles' windows overlap: 38 tile windows of 94² pixels (336 k) cover a union of 145 k pixels on 780125 E1T1DMD1, whose 36 k pixels are valid.
- Each causal branch runs over the whole window, including the 263 frames on the side it never uses.

**Streaming engine (`--engine stream`, `code/slap2_f0/stream.py`).** It computes each quantity once:
- Each causal branch runs once over the trial in chunks, each block carrying the last 2 x dilation frames of its temporal convolution.
- The half-plane branches are streamed the same way: their symmetric convolutions emit each frame d frames later.
- Everything runs on rectangles that cover the tiles' windows, with corners at the windows' parity.
- Window statistics are computed once per output pixel. Pooled features are computed per tile on the tile's own window, since they depend on it beyond the reach.
- The fusion runs at the output pixels only, as matrix products.

Network time for 780125 E1T1DMD1 on the 4060 Ti: 469 s with the reference's 512-frame tiles (GPU busy 87%), 116 s streamed (75%). The engine is equal to `predict_trial` within float32 rounding on the CPU (`test_stream.py`). On 780125 E1T1DMD1 on the 4060 Ti (float16) it differs from the reference by at most 5.1 counts, by 0.38 counts at the 99.9th percentile, and by 0.08% relative at the 99.9th percentile. That is float16 rounding: fp16 and fp32 differ by 3e-4 at the 99th percentile, per `prepare`.


### Where the cost sits today

Convolution MACs per output voxel (valid pixel x frame) for s6_ft on 780125 E1T1DMD1 (`tools/inference_speed/macs.py`):

| geometry | MAC per output voxel |
|---|---|
| tiles, 512 frames (the 8 GB card) | 3.42 M |
| tiles, whole trial (L40S) | 2.14 M |
| streaming, rectangles, `--stream_layout ncdhw` (half-planes with a halo per 256-frame chunk) | 1.52 M |
| streaming, rectangles, `--stream_layout cl` (half-planes streamed once) | 1.39 M |
| low-rate design, factor 2 (40 Hz), streaming | 0.82 M |
| low-rate design, factor 4 (20 Hz), streaming | 0.54 M |

In the channels-last streaming geometry:
- The causal branches are about 57% of the MACs (2 x 54.4 k per input voxel).
- The four half-plane branches are about 41% (4 x 21.3 k).
- The fusion is 2% (29.7 k per output voxel).

The rectangles hold 6.5 pixels per valid pixel. SLAP2 fields are sparse: 13% of the 780125 grid is valid. Dense convolutions pay for the empty part between ROIs and for the 23-pixel reach around each ROI.

MACs are not the limit, though. On the 4060 Ti, convolutions are only 26% of the reference's GPU time; the rest is memory traffic (bias adds, concatenations, GELU, copies). A lower rate inside the network cuts both in proportion.

### Where temporal downsampling can enter without opening the blind spot

The blind spot: the output at frame t never sees frames t - 8 to t + 8 at the pixel and within 4 rows and columns (`gap` 8, `box_radius` 4).

1. **Causal branches (past and future): a low-rate trunk after the first full-rate block.**
   - The first block (dilation 1) stays at 80 Hz.
   - A causal strided convolution (kernel k, stride k) then makes low step j from frames jk..jk+k-1.
   - The remaining blocks run at 80/k Hz with dilations divided by k. For k = 4, dilations 1, 2, 4, 8, 16 at 20 Hz reach 2 x 31 x 4 = 248 frames, plus 6 at full rate: the same 254 frames as now.
   - Frame t takes the newest low step whose frames all lie at or before t - gap - 1, i.e. j = floor((t - gap - k) / k).
   - The few frames between that step and t - gap - 1 reach t only through the full-rate block, as today through its shift.
   - This is exact by construction, like the half-resolution spatial path of the half-plane branch. `test_blindspot.py`'s gradient test applies unchanged.

2. **Half-plane branches: any temporal pooling.** Their hidden set is spatial only: rows at or below r - 5 in the branch's own orientation, at every frame. So they may pool symmetrically in time, run at 80/k Hz and be interpolated back to the frames without touching the blind spot. Cost: 1/k.

   They carry the fast changes shared across the field (residual motion, brightness), which is where the baseline's high-frequency power comes from. The baseline's power above 10 Hz is 3-5% of its (mean-removed) variance (median over pixels), above 20 Hz 1.1-1.6%. The decimation test measures what SILo loses without it.

3. **Output at the low rate, interpolated to the frames.** Linear interpolation mixes low-rate outputs up to k frames away from t. So each low-rate output must be blind to |dt| <= gap + k:
   - the slab branches' shift becomes gap + k + 1;
   - the window statistics' gap becomes gap + k.

   For k = 4: 12 frames (150 ms) hidden at the low-rate samples, so every frame keeps at least its 8 hidden frames on each side. The fusion then runs at 1/k of the frames.

   The price: the network loses 4 frames of the near context on each side. For iGluSnFR4f's fast events that is likely harmless. For slower indicators the window grows anyway (#32).

With 1 to 3 together at k = 4, the cost is about 0.54 M MAC per output voxel against 1.39 M for the same geometry today (2.6x). Memory traffic falls roughly in proportion, since every activation after the first block has 1/k of the frames.

### What the decimation test says

- **Spectrum.** s6_ft's baseline moves by 4-5% of its mean over a trial (median pixel). Of that (mean-removed) power, 10-14% lies above 5 Hz, 3-5% above 10 Hz and 1.1-1.6% above 20 Hz (median over pixels; 780125 and the GFP copy alike).
- **The baseline itself.** Block means at 20 Hz, linearly interpolated, change it by 0.6-0.75% (median relative), 4-9% at the 99.9th percentile. At 10 Hz: 0.9-1.2% and 6-12%.
- **GFP copy against the truth (trial 1).** 40 and 20 Hz leave share found, amplitude, trace r, F0 and false events unchanged within 0.003, 0.04, 0.001, 0.001 and 0.01. 10 Hz loses 0.4 and 1.1 points of share found at injected sizes 0.25 and 0.5.
- **Real data.** 780125, 5 trials x 2 paths, giant silo with the network baseline at the current dev defaults; each arm against full rate. Sources are matched by Hungarian assignment within 2 px; per matched source:

  | arm | path | sources kept, full / arm | F1 | trace r | F0 | amplitude | events per source | event mass pooled |
  |---|---|---|---|---|---|---|---|---|
  | 40 Hz | 1 | 149 / 148 | 0.970 | 0.998 | 1.001 | 0.999 | 1.000 | 1.003 |
  | 40 Hz | 2 | 124 / 119 | 0.971 | 0.998 | 1.001 | 0.999 | 1.000 | 1.006 |
  | 20 Hz | 1 | 149 / 141 | 0.952 | 0.995 | 1.004 | 0.998 | 1.001 | 1.010 |
  | 20 Hz | 2 | 124 / 124 | 0.960 | 0.995 | 1.003 | 0.998 | 1.001 | 1.005 |
  | 10 Hz | 1 | 149 / 143 | 0.938 | 0.990 | 1.008 | 0.997 | 1.002 | 1.015 |
  | 10 Hz | 2 | 124 / 119 | 0.955 | 0.990 | 1.007 | 0.997 | 1.002 | 1.016 |

  On matched sources, 20 Hz changes F0, amplitude and events by at most 0.4%, and 10 Hz by about twice that.

  The source set is more sensitive. Even 40 Hz, whose baseline change is the smallest (0.4% median), moves 3% of the sources; 20 Hz moves 4-5% and 10 Hz 4.5-6%. The sources that move are not only the weakest: their event mass ranks at the 4th-83rd percentile of the matched ones. So SILo's source set reacts to any small change of the baseline at the detection margin, and 20 Hz adds 1-2 points to what 40 Hz already moves.

So a network whose output is sampled at 20 Hz and interpolated to the frames would change nothing that SILo's scores on ground truth resolve. This is the design target k = 4; k = 8 is the first factor that costs small events.

### Distillation plan (no training tonight)

1. **Teacher:** s6_ft, or its successor after the retraining of #48. Run it with `--engine stream` (the same baselines; 3.7x faster than tiles on the 4060 Ti).
2. **Student:** the low-rate architecture above (k = 4; same widths first, then width 24 and half-plane width 16 if the time target needs it). Blind spot built in and covered by `test_blindspot.py`.
   - Warm start: blocks of the teacher's causal branches with dilation 4d map to the student's low-rate blocks with dilation d (same kernels, a natural initialization). The half-plane trunks copy as they are.
3. **Loss.** Online distillation on the training windows: the teacher's forward pass (no gradient, float16) gives mu and var at every voxel of the loss region. The student fits:
   - log mu to the teacher's (squared error, weighted by the teacher's mu / var, so that bright and dim pixels count alike);
   - log var to the teacher's.

   All valid pixels count, not only labeled ones: the teacher's baseline already excludes events, so no event mask is needed. Plus the existing supervised loss on simulated windows (true baseline), at a weight to be tuned, so the student is not bound to the teacher where the truth is known. The teacher's known bias (2-3% low) would otherwise be copied.
4. **Data and cost.** The same 40 sessions and simulation templates as S6. The teacher's forward adds about a third of a training step, so a run costs about 1.3x a fine-tuning run (about 5-7 h on the GPU capsule).
5. **Judging (as for every change, issue #33):**
   - ground truth: GFP 847983 with injected events (share found and amplitude by size, F0 against the true F0, false events on the copy and the original), labeled pixels outside footprints (8 mice), activity-free simulations;
   - time per recorded minute on the L40S and the 4060 Ti.

   Accept if the scores are within the teacher's checkpoint-to-checkpoint spread and the time falls by at least 2x.
6. **If the student cannot match the teacher at k = 4:** k = 2 (0.82 M MAC per voxel), or the teacher's architecture at width 16 (about 4x fewer MACs at full rate), distilled the same way.

## Raw-sample simulation: frames formed as SLAP2 forms them (2026-11-29)

First part of the next version's simulator (decision of 2026-11-27: simulate raw photon samples at the raster's sample times and form frames with the same kernel, reference times and motion). `slap2_f0/rawsim.py`, `tools/rawsim_check.py`; not yet used by `simulate.py`.

**Why.** The next version's statistics maps are normalised by each pixel's own photon-noise expectation, which depends on how often the pixel is sampled in a cycle and where each frame's time falls among its samples. Today's simulator draws frame noise with one fitted 7-tap kernel per trial, so its maps would not read 0 under photon noise.

**A registered frame is linear in the raw samples.** Each raw pixel's value at a frame is the weighted mean of its samples within `max(3 dt, P)` lines of the frame's line, weights `exp(-|line distance| / dt)`; registration resamples the raw pixels by the frame's shift, bilinear over four raw pixels, each weighted by its summed sample weights. The map is fixed by the raster's layout, the frame lines and the frames' motion, which GIAnT-Python writes per trial (`giant export-f0-layout`, `<stem>_F0LAYOUT.h5`, version 2; GIAnT-Python#78, #79).

**Principle.** A virtual trial reuses a real trial's geometry and replaces the photons. The same map gives the noise-free target (from expected samples), the event-free movie (from the baseline's drawn photons) and the input (baseline plus event photons).

**Pieces**
- `FrameEngine(layout, box, frames)`: the raw pixels a window reads over the trial and their slots; per line of the cycle and frame, the cycles in reach and their weights; `pixel_sums` (sample sums per raw pixel and frame), `register` (the ratio of the bilinear sums of sample sums and of freshness, frames grouped by their whole-pixel shift), `frames`. numpy only.
- `tissue_samples(image, origin)`: every sample shows a tissue image on the registered grid at its own line's motion (`line_motion`, `tissue_area`). Registration reads the raw window at `(i - margin + motion)`, so a raw pixel at `(r, c)` shows the registered grid at `(r + margin - motion)`.
- `PhotonModel`: Poisson photons per sample; pulse heights of unsplit and split pulses and the split fraction from histograms measured per recording on dim, isolated pairs of consecutive samples; a pulse is split with the next sample on the line with probability `p_split`, only where that sample is a neighbouring pixel. `expected`, `rates` (the rates that give wanted means, solved along each line), `draw`.

**Checks**
- *The map is exact.* With the recording's own raw samples the engine reproduces the registered movie: 780125 (122 lines per cycle, 2 467 cycles; the densest 96 x 96 px window, 2 254 frames) and GFP 847983 (301 lines per cycle, 995 cycles; 2 242 frames): identical missing pixels, largest relative difference 3e-6 to 5e-6.
- *Pulses* (measured by the exporter): about half of all pulses are split between two consecutive samples (0.49-0.50 in channel 1, 0.48 in channel 2, on 847983 and on 780125), never over three; unsplit pulses average 112-116 raw units, split ones 146-147 (channel 1) and 137 (channel 2); the split fraction is close to uniform. Consecutive samples of neighbouring pixels correlate by 0.17-0.22; across a jump of the scan to another ROI by -0.01.
- *A static brightness per slot is the wrong simulation.* Shuffling a recording's own samples over cycles gives the statistics of a simulation that holds each slot at its mean, not the recording's: the brain moves, so slot means are motion-blurred, and registering a static raw image moves it about (fast variance up by a quarter, correlations at lags 2-4 too high). Each sample has to see the tissue through the motion.
- *GFP 847983, trial 1, path 1, 96 x 96 px, simulated from the recording's mean image moving with the registration's motion* (`python tools/rawsim_check.py LAYOUT MOVIE`), recorded against simulated, medians over pixels in three brightness groups (noise-free mean of 0-0.1, 0.1-0.3 and 0.3-1 pulse heights):

| quantity | recorded | simulated |
|---|---|---|
| correlation of the fast part at lag 1 | 0.648, 0.649, 0.650 | 0.645, 0.645, 0.644 |
| lag 2 | 0.266, 0.267, 0.271 | 0.263, 0.262, 0.263 |
| with the next pixel along a column | 0.228, 0.238, 0.245 | 0.229, 0.234, 0.234 |
| with the next pixel along a row | 0.392, 0.406, 0.420 | 0.354, 0.365, 0.364 |
| fast variance | 28.2, 202, 611 | 30.6, 191, 544 |
| share of zero frames (dimmest group) | 0.173 | 0.132 |

  Lags 3-8 agree within 0.005.

**What is still off**
- Variance and the row-neighbour correlation are 6-13% low at brighter pixels and the variance 8% high at the dimmest. The recording's gain rises with brightness (variance per mean of a raw sample from 105 at the dimmest slots to 138 at the brightest, in its registration statistics), and so does the covariance of consecutive samples (17 to 29 per unit mean); the pulse model has one height distribution and one split probability at every brightness. The cause is found in the next section: the threshold acts on whole events, and dim samples hold a second kind of event.
- The simulated mean image is slightly smoother than the recording's (dim pixels 9% brighter): the mean image is interpolated twice more on the way.

**Cost** (one CPU process, 19 million samples for that window): set-up 0.4 s, draw 0.6 s, frames 1.0 s. Expected samples and exact rates take 4 s, most of it the solve along the lines, which the simulator will replace by rate = brightness / mean pulse height.

**Next:** the virtual trial inside `simulate.py` (baseline, drift, residual motion and events as rates per sample; baseline and events as separate draws), the maps of a virtual trial with registration's definitions, the synchronous-activity kind, and the layout files of the exported sessions.

## Raw-sample simulation: the pulse model calibrated (2026-11-29)

The acquisition deconvolves the detector's events and zeroes those below half a photon count. Dim samples are therefore photon counts, and the pulse model is now built from what the recordings show there (`PhotonModel`, `split_events`; layout version 3 of `giant export-f0-layout`).

**Events are bursts.** An event is one to four consecutive non-zero samples (shares 0.46, 0.49, 0.042, 0.008 at the dimmest samples of 847983). The threshold acts on the whole event: no isolated event has a total below about 50 raw units (a count is about 105), while a part of an event can be as small as 1. The 4% of events that span three samples carry a fifth of the covariance of consecutive samples, so the model draws whole measured bursts: a library of them reproduces the covariance measured directly at dim samples (23.6 against 23.3 per unit mean), where histograms of pairs gave 18-19.

**Dim samples hold a second kind of event.** Its rate does not depend on brightness: 900-1 400 per million samples in either channel of 847983 and 780125, mean about 100 raw units, mostly 60-110 in total. It is a sixth of the events of the dimmest samples and a hundredth at 10 raw units per sample, which is why the variance per unit mean rises from 125 at the dimmest samples to 133 where photon events dominate. The exporter counts the isolated bursts of dim chains by brightness stratum and by type (length, total, split); `split_events` fits each type's rate as a constant plus a term proportional to the stratum's mean (plus one in its square for unrelated events that touch). The proportional term is the photon library (mean event 145, variance per unit mean 133, covariance with the next sample 24.2), the constant the background. A constant share of photon-like events cannot be told from brighter tissue, so the constant is set to zero at the one-sample photon peak. `PhotonModel` draws photon events at the rates it is given and background events at their own rate in every sample; `expected` and `rates` include the background.

**The rise with brightness is not brain motion.** Measured against a second observation of the same pixels 6.6 ms later, the variance per unit mean at the brightest level is 136.5; against the next cycle (28 ms) 137.7; up to 226 ms later 138.6.

**Raw samples, recorded against simulated** (847983, trial 1, path 1; per unit mean, by the mean sample of a chain of slots; the recorded moments against the next visit of the same pixels):

| mean sample (raw units) | 1.8 | 3.7 | 7.2 | 13 | 22 | 41 | 77 |
|---|---|---|---|---|---|---|---|
| share of zeros, recorded | 0.980 | 0.960 | 0.926 | 0.875 | 0.801 | 0.663 | 0.463 |
| simulated | 0.980 | 0.960 | 0.926 | 0.874 | 0.800 | 0.659 | 0.453 |
| variance, recorded | 128.8 | 132.6 | 132.5 | 133.3 | 133.7 | 134.7 | 136.3 |
| simulated | 129.9 | 130.6 | 131.2 | 132.3 | 132.5 | 132.7 | 133.0 |
| covariance with the next sample, recorded | 22.8 | 23.7 | 24.3 | 25.3 | 26.5 | 27.9 | 28.4 |
| simulated | 22.6 | 23.1 | 23.1 | 23.9 | 24.3 | 24.2 | 24.6 |
| two samples on, recorded | 2.6 | 2.8 | 3.3 | 3.5 | 4.0 | 4.4 | 5.0 |
| simulated | 2.8 | 2.8 | 2.9 | 2.9 | 3.0 | 3.0 | 2.8 |

**Registered frames** (the GFP comparison above, same window; `tools/rawsim_check.py` now also reports the variance per unit mean of each group as a ratio of sums, because the two movies' means differ in dim pixels and medians of the variance are then not comparable):

| brightness group (noise-free mean, pulse heights) | 0-0.1 | 0.1-0.3 | 0.3-1 |
|---|---|---|---|
| variance per unit mean, simulated over recorded | 1.01 | 0.98 | 0.96 |
| correlation with the next pixel along a row, recorded | 0.392 | 0.409 | 0.420 |
| simulated | 0.386 | 0.393 | 0.399 |
| along a column, recorded | 0.229 | 0.239 | 0.245 |
| simulated | 0.228 | 0.234 | 0.235 |

Dim pixels without a brighter neighbour are at 0.99-1.00; those beside a pixel three times brighter at 1.02-1.03 (the simulation's tissue is the recording's mean image, which registration has smoothed). A simulation made from a simulation's mean image has the first one's variance per unit mean within 0.6%, so the test adds no bias of its own to that quantity.

**What is still off.** Where more than a tenth of the samples are occupied, the recordings have more variance and covariance than events that add up: at 77 raw units per sample (0.5 events) 2.4% more variance, 14% more covariance with the next sample, and covariance that reaches five samples on. 780125 shows the same. In frames this is 4% of the variance of the brightest pixels and a row correlation 5% low there. Most pixels of iGluSnFR recordings are below 15 raw units per sample, where raw samples and frames agree within 1-2%. One candidate was tried and not adopted: charge after each event that is recorded only where the sample holds other charge fits the extra covariance one to three samples on, but lowers the variance per unit mean at the brightest level where the recording's rises. The exporter keeps the measurement per trial (`photon/level_*`).

**Cost** is unchanged: the background adds one event per thousand samples.

## Raw-sample simulation: virtual trials (2026-11-29)

`slap2_f0/virtual.py` makes a virtual trial from a real trial's geometry (its layout file) and a scene on the registered grid, in photon events per sample. Not yet used by training.

**The scene.** A baseline that is a sum of images, each with its own course in time (the tissue times its drift: bleaching, a global fluctuation, smooth regional ones; `draw_scene`, sizes as in `SimConfig`); sources, each a small footprint with a course (`Source`, `event_course`: the sum of its events' kinetics, an event's size being its peak); and a residual motion of the scene beyond the registration's.

**Every sample sees the scene at its own line**: at the tissue position its raw pixel shows at that line's motion, and at that line's time (`FrameEngine.tissue_series`, `add_source`, `line_course`). Fast events and motion within a frame are therefore sampled as SLAP2 samples them. The photons of the baseline and of the sources are drawn separately, and the one map from samples to registered frames gives four movies (`render`):

| movie | what it is | use |
|---|---|---|
| `movie` | all photons | the network's input |
| `quiet` | the baseline's photons alone, with the detector's background | the movie as it would be without events: the target of the noise estimate |
| `truth` | the expected baseline samples | the noise-free baseline |
| `activity` | the expected samples of the sources | the noise-free activity |

**Rates from a mean image.** `tissue_rate` takes the tissue's photon events per sample as (mean image - background) / mean event, without the solve along the lines. On GFP 847983 (trial 1, path 1, the window above; `tools/rawsim_check.py --virtual`) this agrees with the recording as the exact rates did: variance per unit mean, simulated over recorded, 1.03, 0.98, 0.96 in the three brightness groups (exact rates: 1.01, 0.98, 0.96); correlation with the next pixel along a row 0.383, 0.394, 0.397 against 0.392, 0.409, 0.420.

**Events in frames.** On that raster (each pixel sampled 4-5 times per 28 ms cycle, frames every 12.5 ms with a kernel of 12.5 ms), an event with a 2 ms rise and a 24 ms decay keeps 0.44 of its peak in the 80 Hz frames (SD 0.03 over 549 events at random phases; 0.39-0.49 for 90% of them), 13 ms after its start. The events' photons average 1.02 of their expectation.

**Cost** (one CPU process, 19 million samples, 2 242 frames of 96 x 96 px): a whole trial with three baseline images and 25 sources renders in 9.5 s. Parts: sampling the baseline 2.5 s (1.2 s for one image), each of the four frame formations 1.2 s, each draw 0.7 s, a source 0.04 s. A training window is a part of it.

**Not yet there** (the events are in the next section). The maps of a virtual trial with registration's definitions; the loader. A run's first sample gets nothing from the sample before it (in recordings the unrecorded sample before a run passes parts of its events on), so the first pixel of each scanned run is up to a quarter dimmer than its tissue.

## Raw-sample simulation: sources and events from a recording's statistics (2026-11-29)

`virtual.draw_sources` draws the activity of a virtual trial from one path of GIAnT-Python's `event_statistics.json` (`giant export-f0 --event-stats`; `EventStats`).

- **How many and where.** The statistics give the sources per labeled pixel (sources of the path over the labeled pixels in `export_summary.json`; labeled as the exporter marks it, the 3 x 3 median of the mean image above 3 x its 25th percentile). A virtual trial gets a Poisson number at that density times a factor per trial, placed on the labeled tissue with a probability proportional to its brightness (`EventConfig.brightness_power`; 0 places them anywhere on it alike). The labeling threshold belongs to the whole field of view (`labeled_threshold` of the recording's whole image): a window inside bright tissue has no pixel above three times its own 25th percentile, so `draw_sources` takes the recording's labeled pixels for the window. The statistics do not say where sources sit relative to brightness; this is a guess for the matching test to check.
- **What each does.** Each source takes the footprint width, event rate and event sizes of one of the recording's sources, picked at random. Its footprint is a Gaussian of that width; its events are a Poisson process at that rate (times a factor per trial), with sizes drawn from that source's quantiles (interpolated in the logarithm, tails continued) and the kinetics of `event_course` with SILo's decay. A size is a dF/F: an event of size d adds, at its peak, d times the tissue's brightness at the source's centre (interpolated between pixels, as the samples see it).
- **Synchronous trials** (`sync_prob`): shared onsets as a Poisson process of their own; at each a share of the sources has an event within a few milliseconds. This is the activity that a baseline estimate from neighbouring pixels of the same frame cannot tell from a change of the baseline.
- The statistics describe events above SILo's detection limit (6 noise SDs); smaller events are not drawn.

With the statistics of 847983 with injected events (63 sources, 0.0073 per labeled pixel, median rate 4.1 Hz, median dF/F 0.61) on the GFP window above: 74 sources and 12 800 events in one trial, activity above a tenth of the median baseline in 5% of the pixel-frames; drawing the sources takes 0.5 s, the scene and the render 14 s.

## Raw-sample simulation: the summary maps of a virtual trial (2026-11-29)

The next network takes registration's summary maps as inputs (GIAnT-Python's `<stem>_REGSTATS-80Hz.h5`: how much a pixel varies slowly and fast beyond photon noise, and the skew of its fast part), so a virtual trial has to come with the same maps, with the same meaning. `slap2_f0/trialmaps.py` computes them for any movie on the registered grid.

- **Moments** (`moments`): registration's definitions (variance over the valid frames; variance of 64-frame block means; second and third central moments of a frame less its 65-frame running mean). On the recorded movie of GFP 847983 (trial 1, path 1, the 96 x 96 px window) they equal the statistics file's maps to float rounding (largest difference 1e-6 of the largest value, the same pixels present).
- **Expectation under photon noise**: `mu (g2 m_q + 2 c2 m_qa)` per moment (three terms for the third). `m_q` and `m_qa` depend only on how frames are formed from samples (raster, frame lines, motion); a virtual trial has its template's, read from the template's statistics file (`read_geometry`).
- **Gains** (`gain_curves`, `gains_at`): measured on the virtual trial's own raw samples as registration measures them on a recording (second differences over three successive cycles, 16 groups of slots by brightness; `render(keep_samples=True)` returns the samples). The measurement has a property that matters: its dimmest groups read low (105 against about 125 at 0.6 raw units per sample), because slots are grouped by the mean of the very samples that are measured. The simulated samples reproduce it (108 at 0.5). `PhotonModel.gains` gives the gains the events themselves imply; with those, the dimmest pixels' maps would read 0.04 lower than a recording's.

**Photon noise only, simulated against recorded** (medians over pixels of the normalised maps, by the pixel's mean; the simulation has no drift, motion or events):

| mean (raw units) | 0-2 | 2-5 | 5-15 | 15-45 | 45-150 |
|---|---|---|---|---|---|
| `var_rel`, simulated | -0.023 | -0.041 | -0.025 | -0.003 | +0.004 |
| recorded | +0.017 | -0.031 | -0.020 | -0.000 | +0.013 |
| `fast_rel`, simulated | -0.020 | -0.042 | -0.022 | -0.003 | +0.003 |
| recorded | +0.021 | -0.042 | -0.031 | -0.007 | +0.003 |
| `fast_skew_rel`, simulated | -0.56 | -0.42 | -0.16 | -0.06 | -0.00 |
| recorded | -0.19 | -0.44 | -0.18 | -0.07 | -0.01 |
| `slow_rel`, simulated | -0.019 | -0.036 | -0.029 | -0.010 | -0.018 |
| recorded | +0.033 | +0.004 | +0.067 | +0.102 | +0.120 |

The maps do not read exactly 0 under photon noise in either (the expectation takes a registered pixel's four raw pixels as equally bright), and the simulation has the recording's pattern: within 0.01 for the variance and the fast part above 2 raw units and within 0.04 below. The skew's median at the dimmest pixels is far below its mean in both (the third moment of a few photons is heavy-tailed). The recording's `slow_rel` is its real slow change (drift, motion), which this simulation left out.

**Cost**: the moments of 2 242 frames of 96 x 96 px take 1.5 s, the gain curves of 19 million samples 1.0 s.

**Not yet there**: the shares of zeros and the shared modes (the SVD's weights and time courses, which need a coarse movie of the whole field); the loader.

## Raw-sample simulation: the matching test on GFP (2026-11-29)

`tools/virtual_match.py` asks whether virtual trials can be told from the recording they are made from. For every trial with a layout file, a registered movie and registration's statistics it simulates windows as virtual trials from the recording's own mean image, without activity, and compares pixel by pixel: registration's normalised maps (`var_rel`, `slow_rel`, `fast_rel`, `fast_skew_rel`), the fast part's correlation between frames 1-3 apart, and its correlation with the next pixel along a row and a column. It reports each statistic's medians by brightness and the area under the ROC curve (0.5: recorded and simulated pixels cannot be told apart) of each statistic alone (over the pixels that have it) and of a logistic regression on all of them (over the pixels that have every one), trained on every second trial and scored on the others.

**GFP 847983, trials 1-5 on both paths, two 96 x 96 px windows each (49 000 pixels), default drift:**

| | no residual motion | fast 0.05-0.15 px | fast 0.1-0.25 px | slow 0.04-0.1 px | slow 0.08-0.16 px |
|---|---|---|---|---|---|
| all statistics together | 0.60 | 0.58 | 0.57 | 0.58 | 0.55 |
| `slow_rel` alone, by brightness | 0.51-0.62 | 0.51-0.60 | 0.50-0.57 | 0.51-0.58 | 0.50-0.51 |
| `var_rel`, `fast_rel`, lags 1-2 alone | 0.49-0.52 | 0.47-0.52 | 0.43-0.51 | 0.49-0.52 | 0.49-0.52 |
| row correlation at 45-150 raw units | 0.65 | 0.64 | 0.63 | 0.66 | 0.65 |

Fast residual motion is 20-250 ms, slow 1-10 s. With slow residual motion of 0.08-0.16 px, medians recorded / simulated:

| mean (raw units) | 0-2 | 2-5 | 5-15 | 15-45 | 45-150 |
|---|---|---|---|---|---|
| `var_rel` | -0.026 / -0.033 | -0.027 / -0.028 | -0.011 / -0.009 | +0.004 / +0.006 | +0.012 / +0.015 |
| `slow_rel` | -0.027 / -0.034 | +0.001 / -0.007 | +0.054 / +0.044 | +0.123 / +0.114 | +0.123 / +0.123 |
| `fast_rel` | -0.027 / -0.033 | -0.030 / -0.030 | -0.017 / -0.015 | -0.005 / -0.002 | +0.005 / +0.008 |
| `fast_skew_rel` | -0.59 / -0.59 | -0.33 / -0.29 | -0.13 / -0.11 | -0.04 / -0.04 | -0.01 / +0.00 |
| lag 1 | 0.679 / 0.678 | 0.679 / 0.677 | 0.678 / 0.677 | 0.674 / 0.673 | 0.673 / 0.672 |
| row | 0.376 / 0.371 | 0.377 / 0.374 | 0.386 / 0.379 | 0.402 / 0.386 | 0.413 / 0.390 |
| col | 0.221 / 0.222 | 0.228 / 0.229 | 0.233 / 0.233 | 0.244 / 0.240 | 0.248 / 0.240 |

- **What registration leaves is slow.** Drift alone gives `slow_rel` +0.01 to +0.04 at 15-150 raw units against the recording's +0.12. Fast residual motion raises it but at 0.1-0.25 px also adds fast variance and frame-to-frame correlation that the recording does not have (areas of 0.43-0.46 for `fast_rel` and the lags). Slow residual motion of 0.08-0.16 px gives the recording's `slow_rel` at every brightness and leaves the fast statistics alone. It is now `SceneConfig`'s default; the viewer trials of five sensor sessions had given 0.07-0.22 px of slow local motion.
- **What still tells them apart** is the correlation with the next pixel along a row at bright pixels (0.390 against 0.413; areas of 0.59-0.65 above 15 raw units): the extra covariance of consecutive samples at bright samples that the pulse model leaves out.
- One mouse and two fields: the test should be repeated on the sensor sessions (their fast statistics then differ by the activity) and on new GFP sessions.

**Cost**: a window takes about 14 s (render, maps and frame statistics of the recorded and the simulated movie); ten trials with two windows each 5 minutes on one process.

## Raw-sample simulation: training windows from virtual trials (2026-11-29)

`slap2_f0/virtualdata.py` turns virtual trials into training items. Not yet used by `train.py`.

- **Template** (`VirtualTemplate.load`): one registered trial and path, from its layout file and registration's statistics file; with the event statistics of its path it has activity. The statistics file's mean image becomes the tissue; valid pixels have data in more than two thirds of the frames; the scale is the median of the mean image over them, as for an exported trial. No movie is read.
- **A virtual trial at a window's pixels** (`virtual_trial`): the scene (drift, slow residual motion), the sources, the render and the trial's maps (`trialmaps`, gains measured on the render's samples). The window may reach beyond the registered grid (NaN there).
- **Items** (`VirtualWindowDataset`): the fields of `data.WindowDataset`'s items, so that one model can be trained on both kinds, plus the trial's maps `slow_rel`, `fast_rel`, `fast_skew_rel` and `var_ph`. The target is the noise-free baseline; `noisy`, the noise head's target, is the baseline's photons alone, so the noise head learns the variance of the movie without events (where `movie - activity` holds the events' own photon noise). `mean_image` and `var_map` are the virtual trial's own; `varfac` is the statistics file's `var_q` over its median; `gain` is the photon variance per unit mean of a frame value, median over the template's valid pixels.
- **One render for several items.** The maps are a trial's, so the whole trial is rendered at the window's pixels, and `per_trial` consecutive items (3 by default) cut their frames from one render; an item depends on the seed and its index only.

On GFP 847983 (trial 1, path 1; window of 718 frames x 96 x 96 px, loss region 192 x 48 x 48): a template loads in 4 s; an item with a new render takes 15 s, the next two 0.2 s each (5 s per item on average, against 2.4 s for the template simulator). The template's gain is 8.1 raw units (the network's own estimate for that trial was 7.8); the item's `var_map` over `gain x mean_image` has a median of 1.00.

**Not yet there**: fixed fractions per kind and session; the training script's use of the new kind. The same maps for real windows are in the next section.

## Real windows with registration's maps; GFP recordings with injected events (2026-11-29)

**Maps on real windows** (`slap2_f0/regmaps.py`, `WindowDataset(regstats=...)`). A real window now carries the same four maps as a virtual one (`slow_rel`, `fast_rel`, `fast_skew_rel`, `var_ph`), read from registration's statistics file of its trial (`<stem>_REGSTATS-80Hz.h5`) on the export's box (`cropOriginRC`).

- *Which file.* An export does not name its statistics file. The stem comes from the baseline file's name (`baselineFile`, network-baseline exports) or an attribute `registrationStem`; without either, the candidates are the statistics files of the trial's path. Candidates in a folder with the trial's session token (`<mouse>_<date>_<time>`) come first.
- *Checked on the data.* The export's mean image must correlate with the statistics file's mean on the export's box by 0.999 over the valid pixels; the best candidate is taken. On GFP 847983, a copy registered separately correlates with the original's statistics by 0.9998 where both registrations chose the same anchor, 0.99 where they differ by part of a pixel and 0.91-0.96 where they differ by a pixel; other trials of the same path reach 0.92-0.98. So the check refuses both another trial and another registration of the same trial, whose maps would sit on another grid.
- *Units.* `var_ph` is scaled by the square of the export's scale against the registered movie (1 for the Python exporter).
- Every trial of the dataset needs its statistics file (`find_statistics` reports the ones without); `subtract_frac` cannot be combined with the maps, which describe the movie with its activity; windows of the older simulator carry NaN maps.

**GFP recordings with injected events** (`kind` = `gfp_injected`, GIAnT-Python `giant export-f0-injected`). Their activity is the injected events' photons exactly, so `movie - activity` is the recording itself at every frame. `WindowDataset` gives such trials that target (and `noisy`) whatever `activity_mask` says, full weight on every valid sample, and no trial-edge exclusion, fit-artifact pixels, `w_unfitted` or `event_mask`, which belong to GIAnT's fit; their windows may sit at the trial's ends (`edge_frac`). They can therefore share a dataset with masked sensor trials.

**Not yet there** (then): fixed fractions per kind and session and the training script's use of the kinds and the maps, which the next section adds; session-level maps (`combine_trials`), which virtual trials do not have.

## Kinds of training windows in fixed shares (2026-11-29)

`slap2-f0 train --shares real=0.4,virtual=0.5,gfp=0.1` trains on kinds of windows with fixed shares, instead of `--data` and one probability per window (`--sim_frac`) with trials drawn by the minutes available.

**The kinds**
- `real`: the exported sensor trials (with `--activity_mask`, the movie as target and no loss during activity).
- `gfp`: GFP recordings with injected events (trial files of kind `gfp_injected`, under the root or `--gfp_root`); the target is the recording itself. The original trials of `--gfp_holdout` (default 4,5: the split of 847983) are kept out of training and form the validation set `gfp`, whose targets are exact.
- `virtual`: virtual trials rendered from the training trials' templates (`virtualdata.find_templates`): the layout file with the stem of the trial's statistics file (same grid, frames and alignment file; beside the statistics file, or under `--layouts`), and the event statistics of the trial's path from the export's `event_statistics.json`. A template without event statistics gives trials without activity. Validation sessions' templates form the validation set `virtual`, one rendered trial per batch.

**Shares** (`slap2_f0/mixdata.py`, `MixedWindows`)
- *Per kind.* Each item of a batch goes to the kind that is owed most (its share of the items so far, less what it got), so over any stretch of batches a kind's count is within one item of its share and no batch depends on chance for its composition. The kinds' items are numbered on their own (0, 1, 2, ... per kind).
- *Render groups.* `--per_trial` consecutive virtual items share one rendered trial, kept by the loader worker that rendered it. A `DataLoader` hands batch `j` to worker `j mod workers`, so the batches are split into as many lanes as workers and a group's items are consecutive within a lane. Checked with real loaders (4, 6 and 3 workers; batches of 4, 2 and 8): none of about 400 groups reached two workers, against all of them (half with batches of 8) when the items were numbered without lanes.
- *Per session* (`--session_shares equal`, the default with `--shares`): within a kind the session is drawn first, every session alike, then one of its trials or templates (`data.SessionShares`), so a session's share does not depend on its minutes. An item's session is drawn once and a refused crop (too little loss weight left) is drawn again within it, so the shares hold for the windows returned, not for the attempts; a session that gives no window in 25 attempts is given up for another. `trials` keeps the earlier draw by trial.

**Maps** (`--regstats`): with the folders of registration's statistics files every window carries its trial's maps, and trials without a file are left out (reported). The virtual kind needs them, since its templates are built on the statistics files. The current model ignores the maps.

**Options that carry over**: `--activity_mask` and `--subtract_frac` apply to the real kind's training windows as without `--shares` (never to validation windows or the GFP kind); `--exclude` also keeps a GFP session out. The GFP kind alone needs no sensor trials under the root.

**Records**: `config.json` holds the shares, the GFP training and held-out files, the templates (layout file, statistics file, whether with event statistics, channel) and every trial's statistics-file record; the step lines show the mean loss by kind. Without `--select_on` the checkpoint is chosen on the first validation set of a trained kind (`real`, then `virtual`, then `gfp`), and on the training windows when there is none; the `gfp` and `virtual` sets do not depend on the sensor trials' split.

**Not yet there**: knobs for the virtual scene and events on the command line (`SceneConfig`, `EventConfig` defaults are used, synchronous events included only at their default); the old simulator's validation sets stay as they are and carry NaN maps; the model does not read the maps yet.

## Next version, model: the statistics encoder (2026-11-29)

First of the model changes of the next version (`ModelConfig.stats_width`, `slap2-f0 train --stats_width 24`; off by default). The others (normalised movie channels, weighted same-frame pooling, the same-frame estimate in the temporal arms) follow as further options.

**What it is**
- *Input* (`model.make_stats`, 10 channels per pixel): asinh of the trial's `slow_rel`, `fast_rel` and `fast_skew_rel` (0 under photon noise at any brightness; clamped to +-8), log of `var_ph` over gain x mean image (the pixel's own sampling against the trial's typical one), log of the mean image in scale units, a flag for each of the four maps and one for the pixel. Missing values are 0 with flag 0.
- *Encoder* (`StatsEncoder`): three 3 x 3 layers at full resolution on the window's maps; one context vector per pixel, which reads the maps within 3 px.
- *Modulation* (`Modulation`): after every block of the past, future and half-plane branches the features become `h * (1 + gamma) + beta`, with gamma and beta from a 1 x 1 layer on the context (pooled to the block's resolution; rotated with the half-plane views). The context is also an input of the fusion and modulates its pointwise blocks.

**Properties**
- *Starts as the identity.* The modulation layers start at zero and the fusion's new columns at zero (`load_compatible`), so a checkpoint without the encoder gives the same outputs with it: in a small training run the first validation of the warm-started model equals the last of the model it came from on every set.
- *Blind spot.* The context is constant in time and made of whole-trial maps, as the mean image is. With the modulation and the new fusion columns away from zero, nothing within the gap (and the box) reaches an output; the output does read the maps of its own pixel and of neighbours.
- *Halo.* A branch mixes its modulated features over its own reach, so an output depends on maps up to the branch's reach plus the encoder's. `ModelConfig.spatial_reach` includes the encoder's 3 px, rounded up to whole half-resolution cells (`stats_halo`: 4 px with downsampling by 2): a window with that halo gives the same outputs as a larger one, and because the cells start at the window's corner and the halo grew by whole cells, they group the same pixels as before, so a checkpoint without the encoder gives the same outputs in the wider window. The deep model's window grows from 96 to 104 px a side (17% more pixels). This is why the encoder has no half-resolution path: its reach of 8 px would have made the window 112 px (36% more), and the branches spread the context over 23 px anyway.
- *Memory.* The modulation runs inside the checkpointed block, so its temporaries are recomputed, not stored. `slap2-f0 probe --stats_width 24 --fuse_blocks 4 --branch_mlp 1` measures the deep model with it; not yet measured at the training window.

**Use**: the windows need the maps (`--regstats`); the old simulator's validation windows have none (flags 0). `slap2-f0 evaluate`, `predict` and the streaming engine do not pass the maps yet, so a model with the encoder cannot be run through them: `evaluate` and `predict` stop when the model asks for the maps, and the streaming engine refuses the checkpoint in `check_supported`.

## Next version, model: normalised movie channels (2026-11-29)

Second model option (`ModelConfig.norm_channels`, `slap2-f0 train --norm_channels`; off by default). Every branch's first layer also reads two channels computed inside the model (`model.normalised_channels`) from the inputs it already has: the movie's deviation from the mean image as a fraction of the mean image, and the same deviation in units of the photon noise of a frame value at that pixel, sqrt(gain x mean image x variance factor). Both are 0 where there is no data and clamped to +-20; the deviation is from the mean image itself and only the denominators floor it, at 0.01 of the trial scale, so a frame at its mean reads 0 at any brightness. They are functions of the frame itself and of whole-trial maps, so the blind spot is as before, and the first layers' new columns start at zero (`load_compatible`), so a checkpoint without them warm-starts exactly. They need no maps from registration.

**The inputs on recorded data** (GFP 847983, three real windows of the injected copy's export and three windows of virtual trials from the same trials; 718 x 96 x 96):

| channel | real | virtual |
|---|---|---|
| asinh `slow_rel`: median, 1st to 99th percentile | 0.05, -0.45 to 0.80 | 0.05, -0.47 to 0.90 |
| asinh `fast_rel` | -0.01, -0.22 to 0.41 | 0.00, -0.21 to 0.37 |
| asinh `fast_skew_rel` | -0.07, -1.6 to 2.7 | -0.06, -1.6 to 2.5 |
| log `var_ph` / (gain x mean image) | 0.07, -0.18 to 0.34 | 0.00, -0.18 to 0.22 |
| log mean image / scale | -0.10, -2.6 to 2.3 | 0.17, -2.6 to 2.4 |
| deviation / photon SD: SD over all samples | 1.04 | 1.01 |
| deviation / mean image: SD; 99.9th percentile; share at the clamp | 1.5; 17.7; 0.07% | 1.4; 15.6; 0.05% |

The encoder's inputs are of order 1 and read alike on both kinds, and the deviation in photon-noise units has unit variance on both: the gain and the variance factor describe a frame value's noise at every brightness of this recording. The fractional deviation has long tails at dim pixels, which is what the second channel is for.

## Next version, model: weighted same-frame pooling and the same-frame estimate in the temporal branches (2026-11-29)

Third and fourth model options, both for the box model and both off by default.

**Weighted same-frame pooling** (`ModelConfig.pool_weights` = K, `--pool_weights K`; needs the statistics encoder). The pooled same-frame features weigh every valid surround pixel alike. With K weightings, a 1 x 1 layer on each surround pixel's context gives it K positive weights (softplus, started within a few percent of 1 with a small random layer per weighting, since identical weightings would get identical gradients and stay copies), and each weighting adds its own set of pooled features, sum(w (movie - mean image)) / sum(w mean image) over the square minus the box (`pooled_features(weights=...)`, integral images as before). The network can then pool over the surround's quiet pixels only, so that neighbours that fire together do not read as a brightness change. At the start the weighted features are close to the unweighted ones and their fusion columns are zero, so a loaded checkpoint's output is unchanged.

**Same-frame estimate in the temporal branches** (`ModelConfig.pool_to_arms`, `arm_scales` default 16 px and the whole window; `--pool_to_arms`). The single-frame pooled deviation of every frame of the window (`pooled_frames`: unweighted, and with each weighting) becomes an input of the past and the future branch. A context frame's deviation can then be read against what its surround did in that frame: a local event stands out, a shared brightness change does not.
- A pooled value at a frame depends on that frame only, so the past branch still sees only frames before the gap. The half-plane branches do not get these channels: a neighbour's surround holds the pixel itself in the output frame.
- The weightings enter these inputs as they are (no gradient through them); the weights learn through the fusion's weighted features. This keeps the pooled movies of all frames out of the backward pass.
- The first layers' new columns start at zero, and `load_compatible` matches the first layers' columns by part (inputs, normalised channels, pooled, weighted pooled; `ModelConfig.branch_input_parts`), so an option added to a checkpoint that already has another keeps that one's columns.

**Checked** (`code/tests/test_model_stats.py`): the weighted features against a brute-force sum; every frame's pooled value against the single-frame feature; exact warm start for each option; the blind spot (gap and box) with every option in use; region against full output (to single precision, in which the pooled features are computed); a training run on three kinds with the box model and every option, warm-started from a box model without them at the same scores on the recorded windows.

**Not yet**: memory and time at the training window with all options (`slap2-f0 probe --box_radii 4 --branch_mlp 1 --fuse_blocks 4 --stats_width 24 --norm_channels --pool_weights 4 --pool_to_arms`, on the GPU capsule); the streaming engine refuses checkpoints with any of the options, and `predict` runs only those without the encoder; the three shared modes (SVD) are not part of the model.

## Next version: scoring and running checkpoints that read the maps (2026-11-29)

A checkpoint with the statistics encoder needs its windows' maps wherever it runs. Two more paths now pass them:

- `slap2-f0 evaluate --regstats DIRS`: the real windows carry their trials' maps (`regmaps.find_statistics`; trials without a statistics file are left out and reported). The held-out session's first windows are still the training validation's, with the same scores. The older simulator's windows have no maps (flags 0), so its kinds are not a fair score of such a checkpoint.
- `slap2-f0 predict --regstats DIRS`, `predict_trial(maps=...)`: the trial's maps on the export's grid (`regmaps.export_maps`) are padded like the mean image and cut per tile. Small tiles and one tile over the whole trial give the same baseline and variance, with the encoder, the weighted pooling and the normalised channels in use: the halo (`spatial_reach` with `stats_halo`) covers the encoder at every tile. Every trial needs its statistics file.

- `slap2-f0 predict-registered` (the path of `giant silo --f0-ckpt` and of the staged Code Ocean runs): the statistics file lies beside each registered movie (`<stem>_REGSTATS-80Hz.h5`), on the trial's own grid, so no pairing is needed; a movie without one stops the run before any work, as does the stream engine.

**Not yet**: the streaming engine (`--fast`), which refuses these checkpoints, so inference with the encoder runs at the tile engine's speed.

## Next version, evaluation: recordings scored on their quiet samples (2026-11-29)

`slap2-f0 evaluate --activity_mask` scores the real windows as masked training weighs them: the target is the movie itself, and the samples of the export's `mask/activity` (where a source may be active) have no weight. No fitted activity enters the target, so on a held-out recording the calibration scores say whether the baseline and the noise are right where nothing happens: `z_mean` (mean of (movie - baseline) / predicted SD; 0 expected), `z_var` (1 expected) and `bias_net` against `mean_target`, per pixel class (footprint support in its quiet frames, labeled pixels outside footprints, background). This is the second of the indirect tests on held-out mice ("calibration on quiet samples"); the split by brightness and by the time since the last masked event is not in it yet. The mask's own bias is known from the GFP check (the truncation of the samples that stay).

## Next version, model: what the options cost (2026-11-29)

`slap2-f0 probe --batches 1 --widths 32 --full_res_list 2 --max_dilations 16 --box_radii 4 --hp_width 24 --out_frames 64 --out_px 32 --branch_mlp 1 --fuse_blocks 4 [options]` on an 8 GB GPU: the deep box model on a reduced window (206 frames, loss region 64 x 32 x 32; the training window needs the 48 GB card).

| model | window px | peak GPU memory | s per step |
|---|---|---|---|
| deep | 76 | 2.30 GB | 1.18 |
| + `--stats_width 24` | 84 | 2.89 GB | 1.58 |
| + `--norm_channels` | 84 | 2.91 GB | 1.59 |
| + `--pool_weights 4` | 84 | 2.92 GB | 1.65 |
| + `--pool_to_arms` | 84 | 2.98 GB | 1.67 |

The encoder's halo makes this window 22% larger in area, and that is most of its cost: beyond the area the encoder adds 3% memory and 10% time, the other three options together 3% memory and 6% time. Scaled to the training window (96 -> 104 px a side, 17% more area), every option together comes to about 21 GB of the 44.4 GB card and about 1.36 times the deep model's step time (9.8 h for a run that took 7.2 h); the encoder alone to about 1.29 times. The loader's virtual renders grow with the window as well. Not yet measured at the training window itself.

## Next version, evaluation: injection invariance and calibration on quiet samples (2026-11-29)

Two tools for the indirect tests on held-out mice. Neither needs the true baseline, so both run on sensor recordings; on a GFP control the first also gives the ground-truth scores.

### `tools/injection_invariance.py`

A recording and its copy with injected events (GIAnT-Python's injection tool, with `injection compare` run): a baseline that is right does not move when events are added, and a noise estimate that is the variance without events does not either.

- **Windows on each grid.** The copy's registration re-anchors by up to about a pixel, so pixel-by-pixel differences work only on trials where the two registrations coincide (`tools/gfp_check.py` refuses the others). Here the movie, the baseline and the predicted variance are averaged over a Gaussian window (the injected footprint's width, 1.33 px) centred on each source's position on each registration's own grid, from the truth file; nothing is resampled.
- **Scores.** *Leak*: the baseline's change over the injected activity, summed over sources (0 = none; negative = the baseline of the copy is lower). *Following*: the within-source slope of the baseline's change on the injected activity, 8-frame means. *Noise*: the copy's predicted variance over the original's in the frames with events and in quiet frames, beside what a variance that grows with the events' photons would give (files with `sd`). *Controls*: the same windows 12 px from the sources, where nothing is injected: what the two registrations' difference and the noise leave. With `--truth` (a recording without activity) both baselines against the original movie, at the sources and at the controls. 95% bootstrap intervals over sources.
- **Which registration of the original.** The truth file's positions on the original's grid are those of the registration the injection was planned on. Given another registration of the original, windows placed by them sit a fraction of a pixel off the sources, and on a recording with fine structure that moves a window's mean by several per cent, more than the injected activity: 780125 scored that way showed controls off by up to 5% and a leak of 0.63, and even 0.04 px left 0.27% at one trial-path's controls. Both registrations move the same raster, so the copy's grid lies against the original's by the difference of their frames' shifts (the median over frames). The tool places the original's windows at the copy's positions less that shift whenever the alignment files hold the motion. For the registration the injection was planned on this is the file's own shift to 0.001 px (GFP 847983, all ten trial-paths); where the two differ by more than 0.01 px the trial's line says that the original is another registration. `positions` in the report says which was used (`motion`, or `file` without the motion).
- **Leak by size.** The pooled leak hides a dependence on the events' size, so the leak is also given over the sources in fixed classes of their injected activity (% of the original: 0-0.5, 0.5-1, 1-2, 2-4, 4-8, above 8), with the number of sources in each; the classes compare across recordings, the thirds do not.
- **Checked on a synthetic recording** with grids shifted by (0.4, -0.7) and (-1.3, 1.0) px: a leak of 0.20, a following of 0.10, a baseline 3% low and both kinds of noise estimate are recovered (leak within 0.03, following within 0.01); also with a truth file whose positions belong to another registration of the original, which without the motion in the alignment files gives a wrong leak.
- **Sets of GIAnT source-extraction QC** (`code/run --mode qc_inject`, 2026-12-19, S9 plan 1b). A qc_inject asset holds each set beside the original it was injected into, and `predict_registered` writes their baselines under the same names, so the tool reads them as they are: `--inj <asset>/qc_inject --copy <set>`, the original from the set's `recipe.json` when `--orig` is not given. The original there is the registration the injection was planned on, so the truth file's positions are its own (the measured shift agrees with the file's). Three things the tool did not do before: it read the movie's first channel, while WISC_TEST_REC's set is injected into channel 2 (the truth file's `settings.channel`; `--channel` overrides); it took both registrations' stems as `<epoch>T<trial>DMD<path>`, where the truth file records each registration's own (`alignment`, `copy_alignment`; a copy may number its trials otherwise); and it discarded frames by the focal-shift rule whatever the baselines were predicted with (`--motion_discards auto`, the default now: the rule and thresholds the baseline files record, recNegErr's for files made before the focal-shift rule; files that record different ones are refused, and the rule must be given). On the local wisc set (`D:/GIAnT_testdata/siloref/sdeval/sets/wisc` and `wisc_orig`, xset_inject.py, the recipe qc_inject vendors; 3 trials x 2 paths; s7_ft with `/sd`, channel 2): 235 source-trials, injected +1.32%, controls +0.045% injected and +0.091% baseline change, leak +0.435 [+0.370, +0.503] (+1.06 at 0-0.5%, +0.04 above 8%), noise ratios 1.030 (event frames; photons 1.241) and 1.029. Read in channel 1, as before, the same set gives an injected activity of +0.002% and a leak of +757 [-2422, +3180].

**GFP 847983, all five trials, both paths** (546 source-trials, 4.7% injected; s6_ft with the noise SD, computed 2026-11-29; the others' baselines of 2026-11-26):

| | s6_ft | s4_deep2 | s4_ctrl |
|---|---|---|---|
| leak | -0.107 [-0.141, -0.071] | -0.319 [-0.359, -0.276] | -0.325 [-0.366, -0.282] |
| following | +0.004 | +0.003 | +0.003 |
| baseline below the truth at the sources, original / copy | 2.2% / 2.7% | 2.8% / 4.3% | 2.9% / 4.5% |
| baseline below the truth at the controls, original / copy | 2.5% / 2.5% | 3.1% / 3.0% | 3.1% / 3.1% |
| predicted variance, copy / original, event frames (photons would give 1.96) | 1.17 | | |
| predicted variance, copy / original, quiet frames | 1.16 | | |

- These agree with the single-trial check of 2026-11-26 (all models 2-4% low; the baseline of the copy lower by 11-33% of the injected activity, not higher).
- **Held-out trials 4 and 5 alone** (218 source-trials): s6_ft leak -0.096 [-0.147, -0.040], baseline 2.2% low at the sources and 2.5% at the controls, variance ratios 1.17 and 1.16. These are the trials a network trained on trials 1-3 and 6-7 is scored on.
- **The grid shift.** On the seven trial-paths whose registrations coincide the controls show 0.00-0.03% of the baseline as injected; on the three shifted by 1.3-1.6 px, 0.10-0.14%, against 3.8-6.2% injected at the sources. Pooled over trial-paths the control residual is 0.02%.
- **The noise estimate** does not follow the events frame by frame (1.17 in the frames with events, where the photons double), but it is 16% higher over the whole trial at a source with injected events: it reads the events as spread. A variance target without events should bring both ratios to 1.

**Sensor recording 780125, five trials, both paths** (371 source-trials; injected with the GFP copy's settings: six size classes from 0.25 to 8 at 1 Hz, 24 ms decay; registered without online compensation; s6_ft): pooled leak +0.40 [+0.34, +0.46]; controls 0.01% injected and 0.01% baseline change; following +0.003; variance ratios 1.02 and 1.02 (photons 1.19). The leak differs by path: 0.69-0.73 on each of path 1's five trials, where the events are 0.4-0.7% of the baseline, and 0.00-0.10 on path 2's, where they are 4-5.5%.

**The leak falls with the events' size relative to the baseline, on both recordings:**

| injected activity, % of the original | 0-0.5 | 0.5-1 | 1-2 | 2-4 | 4-8 | above 8 |
|---|---|---|---|---|---|---|
| 780125, s6_ft (sources) | +1.00 (79) | +0.91 (21) | +0.86 (34) | +0.73 (44) | +0.23 (83) | -0.16 (110) |
| GFP 847983, s6_ft (sources) | | +0.83 (6) | +0.59 (39) | +0.22 (121) | -0.24 (203) | -0.27 (175) |
| GFP 847983, s4_deep2 | | +0.80 | +0.53 | +0.07 | -0.50 | -0.50 |
| GFP 847983, s4_ctrl | | +0.80 | +0.51 | +0.05 | -0.51 | -0.49 |

- In these mixed-size sets, sources whose injected activity is less than about 2% of their mean have nearly all of it in the baseline; above 4-8% the baseline of the copy is lower than the original's (by 16-27% of the injected activity for s6_ft, 50% for the S4 models). A pooled leak near zero averages over both kinds of source.
- **Size or brightness.** Every source gets the same events, so a source's relative size is fixed by its brightness and the classes cannot tell the two apart. Per source and trial the leak's rank correlation is -0.88 with the relative size, +0.87 with the brightness and -0.10 with the absolute size on 780125 (-0.54, +0.47 and -0.24 on GFP). At about the same absolute size the dim third of the sources is at -0.1 to -0.3 on both recordings and the bright third at +0.94 to +0.97 on 780125 and +0.02 to +0.49 on GFP. Within the middle and bright thirds the leak falls as the absolute size grows (780125 middle +0.80 to +0.26, GFP bright +0.49 to +0.02), so size counts at a given brightness; at the same relative size (4-8%) 780125's dim third is at -0.10 and its middle third at +0.37, so brightness counts at a given relative size. Copies with other sizes on the same field separate them, by comparing sources of like brightness (each copy has sources of its own, placed independently; no source is in two of them): the next point.
- **Small events are taken into the baseline at any brightness, and large ones are over-corrected** (GFP 847983, trial 1 on both paths, s6_ft; the `small`, `large` and `dense` copies made by the `gfp_copies` mode on the workstation, one with the sizes 2, 4 and 8 from a settings file, and the mixed-size set `847983_inj` on the same trial). "Sizes" in this table are the injection tool's size classes of single events (the event's peak in 200 Hz frames, in units of 25 raw counts); the classes of "injected activity, % of the original" above are another quantity, a source's mean injected activity against its baseline:

  | copy | sizes | sources | injected, % of the baseline | leak | dim third | middle third | bright third |
  |---|---|---|---|---|---|---|---|
  | `small` | 0.25-1 | 114 | 1.0 | +0.84 [+0.82, +0.86] | +0.79 | +0.84 | +0.89 |
  | `847983_inj` | 0.25-8 | 109 | 4.5 | -0.06 | -0.21 | -0.22 | +0.29 |
  | sizes 2, 4, 8 | 2-8 | 105 | 7.8 | -0.15 [-0.22, -0.08] | -0.22 | -0.44 | +0.09 |
  | `large` | 2-16 | 112 | 13.8 | -0.54 [-0.60, -0.47] | -0.26 | -0.59 | -0.78 |
  | `dense` (150 sources, 3 px apart) | 0.25-8 | 281 | 4.9 | +0.11 [+0.06, +0.16] | -0.15 | -0.03 | +0.47 |

  (thirds by brightness: below 14.5, 14.5-28 and above 28 raw units, the same edges for every set. The sets have sources of their own on the same field, so this compares groups of sources of like brightness, not the same sources under other events.) With only the three smallest size classes, 0.8 to 0.9 of the injected activity is in the baseline at every brightness, also in the dim third, where it is 2.4% of the baseline; the mixed set has +0.29 at the same relative size (its bright third, 2.5%). So the mean of the injected activity against the baseline does not decide the leak; what the events are does. With large events alone the copy's baseline is lower than the original's by half of the injected activity, most at bright sources (-0.78); it then lies 9.7% below the truth at the sources (2.3% in the original), and the predicted variance is 1.46 of the original's in the frames with events and 1.44 in the quiet ones. Small events are absorbed and large ones over-corrected, each measured on a copy of its own. The mixed set is what its kinds of event give in proportion to their activity, as far as these copies can tell: a ninth of its injected activity is in the three smallest classes and the rest in the sizes 2, 4 and 8, and the `small` copy and the copy with the sizes 2, 4 and 8 weighted so give -0.04 overall and -0.10, -0.30 and +0.18 in the three thirds, against the mixed set's -0.06 and -0.21, -0.22 and +0.29 (groups of 26 to 42 sources of their own in each set). The copy with the sizes 2, 4 and 8 and the `large` copy differ only in the class 16: without it the bright third is at +0.09, with it at -0.78. The dense copy lies above the mixed set at every brightness (one trial; its controls are too few to check the placement, 2 windows).
- The size here is the events' mean over the trial at the source (1 Hz, 24 ms decay: a mean of 1% is events that average about 40% of the baseline at their peak, before the frames' smoothing). Every source gets the same events, so the small classes are the bright sources, not rare events.
- The two recordings differ in the 2-8% classes (780125 +0.73 and +0.23; GFP +0.22 and -0.24). Whether that is the sensor's own activity, the brightness, or the registration (780125 was not compensated) is not known from one recording of each.
- The held-out GFP trials 4 and 5 alone show the same course for s6_ft (+0.78, +0.54, +0.26, -0.23, -0.27 from 0.5-1% up; 4, 15, 48, 82 and 68 sources).
- This is the indirect test for the next version's arms on held-out mice: the leak by size class, the controls as the check on the placement.

**The same on a sensor recording** (780125, first trial on both paths, registered with online compensation; copies made by the `gfp_copies` mode from a settings file, 60 sources each; s6_ft; no truth, so only the invariance):

| copy | sizes | sources | injected, % of the baseline | leak | controls, injected / baseline change | variance, copy / original |
|---|---|---|---|---|---|---|
| small | 0.25-1 | 106 | 0.4 | +0.87 [+0.84, +0.90] | +0.00% / +0.00% | 1.00 |
| sizes 2, 4, 8 | 2-8 | 94 | 3.6 | +0.19 [+0.09, +0.29] | +0.00% / +0.01% | 1.07 |

- By the sources' injected activity against their baseline: small +1.00 at 0-0.5% (23), +0.95 at 0.5-1% (20), +0.84 at 1-2% (30), +0.78 at 2-4% (31); sizes 2, 4, 8 +1.02 at 0-0.5% (5), +0.94 at 1-2% (3), +0.59 at 2-4% (7), +0.27 at 4-8% (15), +0.06 at > 8% (64).
- Small events are absorbed here as on the GFP control (+0.87 against +0.84). The sizes 2 to 8 are close to neutral where they are large against the baseline (+0.06 above 8%, 64 sources) and absorbed at the few brightest sources, where they are under 2% of it (8 of 94 sources); the recording has sources several times brighter than any of the GFP control.
- Making these copies needed a fix in the injection tool: on this recording it stopped with three seeds in a row because one or two of the 60 sources it had placed had no data at their peak pixel in the stretch the sizes are calibrated on. From GIAnT-Python#84 (dev 72664df, the mode's default now) it moves such a source instead; the small copy above was made with it.

### `tools/quiet_calibration.py`

From `slap2-f0 predict --sd` outputs and the exports' activity masks: outside the mask the movie is the baseline plus noise, so the mean of movie - baseline should be zero and its mean square the predicted variance. The tool reports the bias (% of the movie), the mean and variance of (movie - baseline) / predicted SD, and the ratio of squared residual to predicted variance, by pixel class (footprint support in its quiet frames, labeled pixels outside footprints, background), by brightness (photons per frame: mean image / gain) and by the time since the pixel was last masked. A bias that grows towards the masked events points to tails that the mask does not cover or to a baseline that follows the events. GFP recordings with injected events are scored on movie - activity with every sample quiet. `slap2-f0 evaluate --activity_mask` gives the per-class scores on evaluation windows; this tool adds the splits and works on whole trials.

**GFP 847983 with injected events, exported as a sensor recording** (`giant export-f0` of the injected copy with SILo's sources and activity mask, ten trial-paths; 179 million samples outside the mask; s6_ft, `slap2-f0 predict --sd`). The files are ordinary exports, not `export-f0-injected` ones, so the injected activity is not subtracted: the quiet samples are those the mask leaves, and they still hold the injected events that got no source.

| | bias % | z variance | squared residual / predicted variance |
|---|---|---|---|
| all | +2.1 | 0.99 | 1.00 |
| footprint support, quiet frames | +2.0 | 0.99 | 1.00 |
| labeled outside footprints | +2.6 | 1.02 | 1.02 |
| background | +1.1 | 0.98 | 1.00 |
| 0-0.25 photons per frame | +0.2 | 0.97 | 0.98 |
| 0.5-1 | +2.8 | 0.99 | 0.99 |
| 1-2 | +3.4 | 0.99 | 0.99 |
| above 4 | +1.6 | 1.01 | 1.01 |

- The baseline lies 2.1% below the movie outside the mask, most at 1-2 photons per frame. Against the truth the window scores give 2.2-2.5% at the sources and the controls; these are other pixels, so how much of the 2.1% is injected activity that the mask left cannot be read from the comparison. The predicted noise is the spread around the baseline to within 3% in every class and brightness.
- By the time since a pixel's last masked frame the bias is flat (1.8-2.1% from under 0.1 s to over 2 s; 2.4% at pixels never masked before): no deficit towards the masked events, which is what the split would show if their tails were left unmasked or the baseline followed them.
- Not yet run on a sensor recording: it needs an export with activity masks and predictions with the noise SD on it.


## Raw-sample simulation: registrations with online compensation (2026-11-29)

All future exports register with online compensation (`giant register --compensate-online`; the f0v3 exports were the last without). GIAnT-Python writes layout files for such registrations from version 4 (GIAnT-Python#82); the frame engine now reads them, so virtual trials can be made from them. `slap2_f0/rawsim.py`, `tests/test_rawsim.py`.

**What changes in the map.** Without compensation a sample belongs to its slot's raster pixel. With it, registration moves each sample by its line's online offset less the frame's own (rows follow y, columns x) and leaves it out if that lies outside the window. A version 4 file holds every line's offsets (`lines/x`, `lines/y_eff`), each frame's own (`frames/ref_xy`) and every slot's raster position (`slots/row`, `slots/col`); its pixel list is every pixel a sample can land on, and `slots/pixel` is -1 for a slot whose own pixel is not among them.

**The engine.**
- `read_layout` reads versions 3 and 4. A version 3 file gets its slots' positions from its pixel list; a version 3 file that says it is compensated is refused.
- For each line of the cycle the samples in a frame's reach are grouped by where they land (the line's offset less the frame's): one group per displacement, with its frames, weights and destination pixels. Sample sums and freshness are summed per group, so a frame whose reach spans a switch of the correction takes each sample at its own place. Without compensation there is one group per line and the arithmetic is what it was.
- A window's slots are all that can land in it, also those whose own pixel lies outside (`slot_pixel` -1).
- *Where a sample looked.* A frame's shift is measured in the DMD coordinates of its own offset, so the brain's motion in the DMD's fixed coordinates is the shift plus that offset. This is what changes smoothly between frames; `line_motion` interpolates it over the lines and takes each line's offset off. A raw pixel sampled on a line then shows the registered grid at its position less this motion, as before, and the motion steps where the correction switched. `tissue_series`, `add_source` and `tissue_area` use it unchanged.

**Checks**
- *The definition* (synthetic raster, offsets switching every 15-40 lines, whole frame and three windows, one of them at a corner): the engine's frames equal a direct evaluation, missing pixels included; with the offsets ignored they differ.
- *A still brain under a switching correction* gives any image back exactly; a brain that moves smoothly gives a plane back with the error of the same raster without compensation (the motion's change within a frame's kernel). Samples taken as if the frames' shifts were the motion are wrong where the correction had switched.
- *Recorded data* (GFP 847983 registered with compensation; trial 1 path 1: x offsets -9 to 3, y 0 to 4, 273 changes of the frames' own offset; trial 4 path 2: 565 changes). With the recording's own samples the engine reproduces the registered movie: whole window of trial 1 path 1 (885 frames, 539 of them at a change), and the densest 96 x 96 px window of both trial-paths (2 315 and 460 of the windows' slots have their own pixel outside): identical missing pixels, largest difference 6e-5 to 8e-5 raw units (relative 4e-6 to 7e-6). Ignoring the offsets changes the frames by 2.7-4.5 raw units on average.
- *A second recording* (sensor session 780125, six trials registered with compensation; 122 and 179 lines per cycle, x offsets -1 to 11 and -9 to 0, y -10 to 2 and 0 to 4, 542 and 353 switches in a trial): the densest 96 x 96 px window of trial 1 path 1 (960 frames, 638 at a change) and of trial 3 path 2 (876, 529) equal the registered movie, with identical missing pixels and a largest relative difference of 7e-6 and 4e-6. Ignoring the offsets changes the frames by 13 and 2.2 raw units on means of 192 and 11.
- *The sign of the motion, on the recording.* Between consecutive frames the shift changes by a median of 0.66-0.71 px where the frames' own offset changed and 0.08-0.11 px elsewhere; the shift plus the offset changes by 0.08-0.13 px at the changes, as elsewhere. Per line, the motion steps by up to 4 px and the motion plus the line's offset by at most 0.02 px.
- *Virtual trials from compensated layouts* (`tools/virtual_match.py`, the ten trial-paths, two windows each, 52 000 pixels, default scene): area under the ROC curve of all statistics together 0.545, as for the registration without compensation (0.55). `slow_rel` is higher in a compensated registration (recorded +0.09 to +0.23 by brightness, against -0.03 to +0.12 without) and the virtual trials follow it (+0.07 to +0.22; areas 0.50-0.52). What still tells them apart is the row correlation at bright pixels (0.391 against 0.414; areas 0.60-0.67 above 15 raw units), as before. A window takes about 18 s with other jobs running (14 s before on a quiet machine).

- *A sensor session through the same tool* (780125 with compensation, twelve trial-paths, 103 000 pixels; the virtual trials have no activity, the recording has): area 0.69 for all statistics together. Between 2 and 5 raw units (38 000 pixels) no statistic tells them apart (areas 0.50-0.52). Above 15 raw units the recording has what activity adds: `slow_rel` +0.51 to +0.68 against +0.16 to +0.23, `var_rel` +0.05 to +0.08 against 0.00, higher correlations between frames and with the neighbouring pixels (areas 0.6-0.78). Below 2 raw units (8 000 pixels) the recording's fast variance and skewness lie below the simulation's (`var_rel` -0.05 against 0.00, `fast_skew_rel` -0.96 against -0.45), which the GFP recording did not show. The comparison with events in the virtual trials, drawn from the session's own statistics, is still to do.

**Not covered.** Invalid samples are still not reproduced (none in the checked trials). Without activity the matching was run on one mouse (GFP).

## Next version, data: GFP training copies (`code/run --mode gfp_copies`) (2026-11-30)

The training data of the kind `gfp`. A GFP recording has no activity, so events injected into a copy of its raw samples are known exactly: the copy's movie less the injected activity is the true event-free movie, under the recording's own noise, motion and sampling. The injected events can be redrawn without limit; the recording under them stays two fields of one mouse (847983, seven trials of 28 s on each path). `code/gfp_copies.py`, `code/tests/test_gfp_copies.py`; nothing has been run on Code Ocean.

**What the mode does**, for every GFP recording named with `--datasets` (they must be named: events go into each, and a capsule holds sensor recordings too):
1. the original: trial table, registration with online compensation (as all exports from now on), registration's statistics files and the raster layouts;
2. each copy: events injected into a copy of the raw data (GIAnT-Python's injection tool), the copy registered the same way, its registration recorded in the truth file (`injection compare`), and the trial files written (`giant export-f0-injected --expected`: movie, drawn and expected injected activity, footprint supports, kind `gfp_injected`).

An injection that stops because a source it placed cannot be calibrated (no data at its peak pixel in the stretch the sizes are calibrated on) is tried again with other sources, up to three seeds; `copy.json` has the seed used. On a compensated registration of GFP 847983 this happened with two seeds in a row when only the first trial was injected, and with none of the nine copies' seeds when all trials were (below): sources are placed on pixels that have data in every injected trial, and with one trial that leaves pixels the correction's offsets cover only part of the time. The copies' raw data are deleted as each copy is finished. Kept per copy: the trial files, the truth file, the statistics files (the maps the network reads), and for the trials held out of training (4 and 5) the registered movies and alignment files, so that `tools/injection_invariance.py --inj <asset> --copy <copy> --orig orig` scores a trained network on new events. A trial that the export skips is listed in the copy's report and does not fail the copy, provided the export accounted for every trial-path; a step that ends abnormally fails it, and an original whose registration or layouts fail stops the recording with its log kept.

**The copies (proposed; `COPIES` in `code/gfp_copies.py`, or a JSON file with `--gfp_spec`)** (nine with `sync`, added after the first eight)

| copy | events per source | size classes | sources per path | smallest distance |
|---|---|---|---|---|
| `base` | 1 Hz | 0.25-8 | 60 | 6 px |
| `sparse` | 0.3 Hz | 0.25-8 | 60 | 6 px |
| `busy` | 3 Hz | 0.25-8 | 60 | 6 px |
| `small` | 1 Hz | 0.25, 0.5, 1 | 60 | 6 px |
| `large` | 1 Hz | 2, 4, 8, 16 | 60 | 6 px |
| `dense` | 1 Hz | 0.25-8 | 150 | 3 px |
| `dense_busy` | 3 Hz | 0.25-8 | 150 | 3 px |
| `small_busy` | 3 Hz | 0.25, 0.5, 1 | 60 | 6 px |
| `sync` | 1 Hz, about half at onsets common to all sources | 0.25-8 | 60 | 6 px |

- `base` has the settings of the ground-truth set `847983_inj` with other sources and events (every copy has its own seed, fixed by its place in the list). Sizes are the injection tool's (peaks in 200 Hz frames, in units of 25 raw counts); decay 24 ms and footprint width 1.33 px as before.
- Rates and density span sparse to busy fields. `small` and `small_busy` hold only events that add little to a bright source's mean, which the present networks take into the baseline; `large` holds those the baseline over-corrects for. `small` and `large` also put other sizes on sources of the same brightness, which the size-or-brightness question above needs (scored on the held-out trials).
- `sync` has activity in many sources at once, which pooling over the pixels of a frame could take for a change of the baseline: about half of every source's events (0.53 at these settings) come at onsets common to all 60 sources of the path, with sizes of their own (`sync_share` 0.5; GIAnT-Python#83, dev 6ce6cd3, which the mode now checks out). In the other copies every source's events are independent.
- All seven trials are injected in every copy; the loader holds trials 4 and 5 out (`--gfp_holdout 4,5`), so the same copies give the validation set and the held-out scores.

**Training with them**: `slap2-f0 train ... --shares gfp=<share>,... --gfp_root <asset>/<session> --gfp_holdout 4,5 --regstats <asset>/<session>`. A trial file is paired with its statistics file by its `registrationStem` and its mean image; a copy's own file agrees exactly, the original's and other copies' less.

**Checked**
- With a stub in place of GIAnT-Python's commands: settings and seeds reach the injection, only the files above reach the results, failures are reported per copy, a rerun replaces a copy.
- With the real commands on the workstation's CPU (847983, the first 30 s: one whole trial on both paths and a trimmed one; copies `small` and `dense`, and later `large` with the mode as merged, which ended normally with the trimmed trial reported as skipped): every step ran for the original (trial table, registration with compensation, layouts) and for both copies (injection of 60 sources and of 150 sources 3 px apart, registration, comparison, export), and the results folder holds what is listed above and nothing of the work. The export skips the trimmed trial ("no valid pixels") and exits 1; that run was made before the mode took this as a per-trial report, so it called both copies failed, and the report's reading was then checked on its logs. The trial files are of kind `gfp_injected` with their `registrationStem`, 0.17 GB each, and the drawn injected photons are 1.001 of the expected.
- The loader's `gfp` kind on real files (the existing copy `847983_inj`, five trials on two paths, exported with `giant export-f0-injected`; its statistics from `giant reg-stats`): all ten trial files are paired with their statistics files, the windows of trials 1-3 train and those of trials 4-5 are the validation set that the checkpoint is selected on (`gfp_balanced`); four steps of a reduced model with the statistics encoder and the other options ran on the CPU.
- The run script's branch for the mode, as a dry run with stand-ins for `python3`, `git` and `nvidia-smi`: it checks out GIAnT-Python a673714 and calls the driver with the data, results and scratch folders and the options given; the driver was then run with exactly those arguments (recordings not named, an unknown copy, a recording that is not attached: each refused with its message).
- The nine copies' injections with the real tool, their settings and their seeds, on the five local trials of 847983 registered with compensation: all nine ran at the first seed (6.2-6.5 min each on the CPU, 8.7-9.3 min with 150 sources). In the `sync` copy 8 to 19 onsets per trial and path are common to all 60 sources, 0.41 to 0.64 of a source's events are at them, and no onset is shared by only some sources.
- Not checked: the mode on the capsule, a recording of seven whole trials, the GPU. A first run with one copy (`--copies base`), scored with the invariance tool on trials 4 and 5, would settle these before the other seven are made.

**Cost (estimates from the workstation; nothing was timed on Code Ocean).** For the two whole trial-paths: injection 3.8 min (9.6 min with 150 sources), registration 9-11 min, comparison under a minute, export 7-8 min. A copy of the whole recording (14 trial-paths) would take about 9 min to inject (12 min for the dense ones; from the injections of five whole trials, which took 6.3-6.5 and 8.7-9.3 min) and, with the export on the CPU, 58 min to export; registration on the capsule's GPU has been about a minute per trial-path. With the export's frames formed on the GPU (`--device auto` uses it) a trial file took 89 s on the workstation's GPU against 4 min on its CPU, 21 min for a copy. That is about 50 min per copy and 7 to 8 instance-hours for the nine on one GPU machine, or the same split over machines with `--copies` (each run registers the original again). The asset holds about 2.4 GB of trial files and 1.4 GB of held-out movies and alignment files per copy, 35 GB in all.

**First run on Code Ocean (2026-11-30): the recording has 41 trials, and the work was on the system disk.**
- The attached recording (847983_2026-02-24_08-47-45) has 41 trials on two paths, 82 trial-paths of about 0.3 GB of raw data and 29 s each; the workstation's copy, which every check above used, holds the first five. The seven trials named above were an assumption, and the cost below was worked out for 14 trial-paths.
- The run (`--copies base`, the whole recording) stopped in the original's registration: 13 trial-paths were registered, the other 69 failed with "No space left on device". `code/run` had put the work in `/root/capsule/scratch`, which is on the 5 GB system disk; the results disk has 300 GB. The registration went on to the last trial after the disk was full, so the run took 57 minutes.
- Measured on the L40S: the trial table 69 s; registration with online compensation 36 s per trial-path (the 13 that were written).
- Changed with this: the work is done under `results/gfp_copies/_work`, on the results disk, and removed at the end (the driver's default; `code/run` no longer names a scratch folder). The registration is not started unless the work and the copies fit on their disks (together where they share one, as on the capsule): about 3.5 times the raw data used at a time (the original's registration, one copy's raw data and its registration) and 0.75 times per finished copy (trial files, the kept trials' movies). `--gfp_max_trials N` (`gfp_copies.py --max_trials`) uses the recording's first N trials (its N lowest trial numbers), whole and under their own numbers, through a folder with links to their raw files and to the recording's other files; with the first five the run is the one checked on the workstation.
- Not measured yet on Code Ocean: the injection, the comparison and the export. On the workstation they took 3.8, 0.6 and 8 minutes for two trial-paths; if they scale with the trials, a copy of all 82 trial-paths takes hours, and nine of them several times the 7-8 instance-hours estimated for 14.

**Code from GitHub in place of the capsule's (`code/run --f0_ref <commit, branch or tag>`, any mode).** The run script clones slap2-F0-network at that ref and goes on in its `code/run` with the same parameters; the environment stays the capsule's. A push to a capsule from outside leaves its workspace with the old files until their owner discards them in the IDE, and runs use the workspace: with `--f0_ref` a change of the code needs a commit on GitHub only. `--mode selfcheck` writes which code runs (`results/logs/selfcheck.txt`: the code folder, its commit, the disks). Tried outside a capsule (`CAPSULE_ROOT` and `F0_REPO` in the environment name another root folder and repository): without a ref the script's own folder runs; with a commit or a branch name the clone at that commit runs and reports it; an unknown ref, or a file's path in place of one (which `git checkout` alone would accept, staying on the default branch), ends the run with exit 1 before anything else. GIAnT-Python's ref (`--giant_python_ref`) is checked out the same way. The Python package is the checkout's too: `python3 -m slap2_f0.cli` puts the working directory before `PYTHONPATH`, and a run started in the capsule's `code` folder would import the capsule's package under the checkout's commit, so the script sets `PYTHONSAFEPATH` (Python 3.11 on: the working directory is left out of the import path) and stops if `slap2_f0` would still be imported from elsewhere. Tried from a folder that holds another copy of the package: the checkout's is found; with a `python3` that ignores `PYTHONSAFEPATH` the run stops.


## S7: masked fine-tuning on the re-extraction's exports; s7_ft is locked in (2026-11-30)

**In short.** S7 is S6's recipe on the re-extraction's exports, with real windows fine-tuned on the movie and the loss zeroed during activity (`--activity_mask`, #36). On the GFP control with injected events, s7_ft beats s6_ft on every bias and error measure. Its baseline is closer to the truth without activity (1.75% below instead of 2.29%) and at the injected sources (0.61% instead of 3.02%). One change goes the other way: at active sources the baseline now rises by 17% of the mean injected activity, where s6_ft's fell by 12% of it (so that 112% of the injected activity was removed). The user locked in s7_ft on 2026-11-30.

**What the run was trained on.**

- **Data:** the 38 exports `f0v3_<session>` of the re-extraction (#31), 5 min per session.
  - Made by GIAnT-Python's SILo with the s6_ft network baseline and the Python exporter, at GIAnT-Python 0584a32.
  - Registrations without online compensation. All exports from now on use online compensation.
  - Split: 30 sessions for training, 4 for validation (878030, 794237, 834788, 804730) and 4 held out (776270, 810196, 829704, 876767), as in S4 and S6.
  - 17,161 s of training path-time, about a third of S6's; the earlier held-out comparison found that more mice help and more minutes do not.
- **Masks:** `mask/activity` of these exports widens each crossing by 0.15 s (channel 2's decay constant). The intended widening is 2 × the activity channel's 24 ms. GIAnT-Python#77 fixed it for future exports, and the user chose to train on the existing files. So the masks hide more frames than the corrected rule would: on the GFP check copies, 45–50% of footprint samples instead of 35–39%. All 814 training files are of this kind; the training log counts them.
- **Recipe:** the deep architecture.
  - Pretraining on simulations built from these exports: 3,000 steps from f0v6r_run, 3.7 h.
  - Fine-tuning on real and simulated windows: 1,700 steps, 2.7 h. In it, `--activity_mask` replaced `--event_mask 0.5`.
  - Validation is unchanged (movie − activity), so its scores compare with earlier runs.

**Held-out evaluation** (ES7_mask on the 8 sessions' f0v3 exports; `tools/trusted_scores.py`). Three checkpoints: s6_ft (the model locked before), s7_pre (S7's pretrained model) and s7_ft (fine-tuned, step 1,700). Mean over the 8 mice; error is the 8-frame error in % against the mean image (lower is better). A positive bias means the baseline is below the target.

| measure | s6_ft | s7_pre | s7_ft |
|---|---|---|---|
| real labeled pixels outside footprints, error | −3.24 | −2.49 | −3.47 |
| activity-free sims: footprints / labeled / background | −26 / −31 / −22 | −22 / −28 / −29 | −32 / −38 / −30 |
| dim activity-free sims: footprints / background | −11 / −21 | +4 / −25 | −14 / −29 |
| bias: real labeled / real background | +1.50 / +1.05 | +2.08 / +0.68 | +1.16 / −0.02 |
| bias: activity-free / dim activity-free | +2.03 / +2.78 | +2.12 / +3.35 | +1.40 / +2.28 |

- **Real labeled pixels:** s7_ft is better than s6_ft in 5 of 8 mice (mean −0.23 points), which cannot be told apart. It is better than s7_pre in all 8.
- **Simulations:** the evaluation's simulations come from the f0v3 exports, like S7's training simulations; s6_ft's came from the older exports. Part of S7's lead on them may be that match.

**Ground truth: GFP 847983 with injected events** (trial 1, both paths; `tools/gfp_check.py`, `tools/gfp_mse.py`; the same prediction code as s6_ft's baselines). Mean of the two paths:

| measure | s6_ft | s7_ft | s7_pre |
|---|---|---|---|
| baseline below the movie, no activity | +2.29% | +1.75% | +2.53% |
| same, dim / mid / bright third of pixels | +0.67 / +3.28 / +2.15 | −0.02 / +2.30 / +1.71 | −0.19 / +3.16 / +2.51 |
| baseline below the truth at injected sources | +3.02% | +0.61% | +2.89% |
| leak: share of the injected mean activity in the baseline | −0.12 | +0.17 | −0.05 |
| leak, least / middle / most active third of sources | +0.24 / −0.22 / −0.33 | +0.44 / +0.12 / −0.01 | +0.26 / −0.14 / −0.20 |
| following the events' time course | 0.003 | 0.003 | 0.002 |
| 8-frame error vs the truth, all pixels (original) | −0.25% | −0.44% | +0.13% |
| same at injected source cores (oracle −3.72%) | −2.17% | −3.57% | −2.41% |

- **Better than s6_ft** on the bias without activity (in every brightness third), the bias at sources and the 8-frame error. At source cores the error comes close to the oracle.
- **The leak changes sign.** s7_ft's baseline at active sources sits higher, by 17% of their mean activity and 44% at the least active third. It is a level shift: the baseline does not follow the events in time. Part of s7_ft's near-zero bias at sources is this rise offsetting its 1.8% low level elsewhere. The masked loss gives no real-data signal during activity, so only the simulations constrain the baseline there; the over-wide masks add to that.
- **Fine-tuning does the work:** S7's pretrained model is no better than s6_ft.

**Locked in (the user, 2026-11-30): s7_ft** = S7_mask fine-tuned, step 1,700.
- File: `Z:/kaspar.podgorski/f0_codeocean_state/locked/slap2_f0_s7_ft.pt`, sha256 196353df…8e51. Its README has the evidence and hashes.
- On Code Ocean: `/root/capsule/data/f0s7_mask/steps/step_001700.pt` (asset "slap2-F0 S7_mask fine-tuning run").
- s6_ft stays in the folder.

**Issues the new data showed, and what was done.**

- **No statistics sidecars.** The Python exporter writes no `slap2_f0` stats sidecars, so training first computed every trial's statistics from the movies: 929 files in 2.5 h. That time also counts against a stage's `max_hours`, and cut the first smoke run's pretraining to one step. The statistics are now the data asset `f0v3_stats`, passed with `--stats_from`. New exports need sidecars or such an asset.
- **Pushes from outside reach runs only after the IDE's listed changes are discarded.** This is true of the GPU capsule as of the stage capsule. Until the user did, a run used the old code (`unrecognized arguments: --activity_mask`).
- **Checkpoint compatibility.** S7's checkpoints save `window.activity_mask`. Code older than #36 refuses them in `load_checkpoint`, even though the field only affects training. The GFP check used copies without it, to keep s6_ft's prediction code.

## Next version, training: first probe with the three kinds on Code Ocean (2026-11-30)

A short run of both stages with the statistics encoder (`--stats_width 24`, 30 steps each), from S7's pretrained checkpoint, on 30 training and 4 validation sessions (exports, registration assets for the statistics files, layout assets), S7's run and trial statistics, and a five-trial GFP copy: 105 data assets. Stage 1 `--shares gfp=0.4,virtual=0.6`, stage 2 `--shares real=0.5,virtual=0.25,gfp=0.25 --activity_mask`; `--regstats` and `--layouts` name the whole data folder.

**What it showed before it stopped**
- The 105 assets attach. Trial statistics of 929 files were read in 127 s (from the statistics asset).
- Statistics files were paired with 921 of 939 trials. The five unpaired ones that the log lists are trials of 780125_2025-03-18, path 1: the best statistics file agrees with the export's mean image by r = 0.22 to 0.28 only, so that path's export and its registration asset are not of one registration. They are left out, as intended.
- Templates for virtual trials: 796 of 796 training trials and 115 of 115 validation trials.
- The checkpoint without the encoder starts the model with it: 394 tensors copied, 1 widened, 82 new; 499,460 parameters; window 718 frames by 102 by 102 pixels for a loss on 192 by 48 by 48.
- It stopped at the first validation, in a loader worker: `PhotonModel.from_layout` raised "no pulses were measured" for one template. A layout file can hold no pulses for a channel (no burst library, empty height histograms), and the search for templates did not look.

**Changed with this**
- `find_templates` builds each layout's photon model once (`PhotonModel.from_layout`) and leaves a trial without one out of the templates, with a line of the report that names the file, the channel and the reason. The trial stays in the other kinds.
- A template that fails to load in a worker now names its layout file in the error.
- The time of the two pairing steps is printed (`statistics files paired in ... s`, `templates found in ... s`). The run took 38 minutes in all, the machine's start included, and ended at the first validation; the log accounts for 127 s of that (the trial statistics), so where the rest went is not known yet.

**Not measured yet**: step time and memory with the encoder, and the wait for rendered virtual trials on 16 CPUs. The probe did not reach a training step.

**Second probe (code at #61, the same settings): both stages ran to their end (exit 0, 77 minutes with the machine's start).**
- Setup before the first validation, stage 1 / stage 2: trial statistics 127 s / 21 s (stage 2 has stage 1's cache); statistics files paired in 177 s / 153 s; templates found in 1168 s / 1166 s.
- 23 trials have no photon model (no pulses were measured in their layout file): 10 of 796 training trials and 13 of 115 validation trials. The log names 809047_2025-11-05 path 1 and 828408_2025-11-13 path 2 and 18 more.
- GPU memory with the encoder: 19.8 GB and 19.9 GB at the peak, of 44.
- Stage 2 started from stage 1's `best.pt` (477 tensors copied); its windows were real 30, virtual 15, gfp 15.
- Each stage made one training step only. `--max_hours` (0.2 here) counts from the start of the process, and the setup and the first validation took 31 and 27 minutes. The single steps took 55 s (40 s of it waiting for the first rendered trial) and 21 s (4 s waiting): the step time in a running stage is still not measured.

**Changed after it: the setup.**
- The search for templates took 20 minutes because it read every layout file whole to build its photon model; on the workstation that takes 0.03 s per file, on the capsule's data mounts 1.3 s. `_no_photon_model` now reads the file's pulse counts only (the burst library's counts and examples, else the height histogram of single pulses), which are the conditions of `PhotonModel.from_layout`.
- A trial's statistics file is looked for in the folder nearest to the trial file first, among those of its session (`regmaps.find_statistics`). The copies of a GFP recording hold ten registrations with the same stems in one session folder (the original and nine copies); before, all ten were read for every trial and the best taken, now a copy's trial takes its own copy's file after one read. For a sensor trial, whose export and registration are different assets, every candidate of the session is as near as the other, and nothing changes.
- For the runs: `--max_hours` must leave room for the setup of each stage.

**Third probe (code at #62, 60 steps and three validations per stage): both stages ran to their end (exit 0, 99 minutes with the machine's start).**
- Setup, stage 1 / stage 2: trial statistics 127 s / 21 s; statistics files paired in 151 s / 146 s; templates found in 1126 s / 1246 s. The change of #62 to the photon check did not shorten the search for templates, so reading the layouts whole was not what took the time.
- A training step with the encoder took 3.76 s in both stages (batch 1, two windows per step), with no wait for data after the first step: twelve loader workers keep up with the rendering of virtual trials. GPU memory 19.8 GB and 19.9 GB at the peak.
- A validation with 8 windows per set (real and sim per validation session, tr, gfp, virtual per validation session: 112 windows, without the free and fast sets) took 237 s and 233 s, about 2.1 s per window.
- From these: 3000 and 1700 steps take 3.1 h and 1.8 h with the encoder. A validation as in S7 (48 windows per set, with the free and fast sets: 1056 windows) would take about 37 minutes if those sets cost the same per window, which is not measured; seven per stage would cost more than the steps. With 16 windows per set and five validations per stage the validations take about 2 h per arm.

**Changed after it: the search for templates.**
- A stem (`E1T1DMD1`) is every session's. `find_templates` compared each trial's statistics file with every layout file of its stem (`_same_trial` opens both files) and only then kept the nearest. With 34 sessions a trial with a low trial number was compared with the layout files of all of them instead of one.
- Now the candidates beside the statistics file are checked first, then those under a folder with the session's token, then the others, and a farther group only if none of the nearer is the trial's. The templates found are the same. The paths of the layout files are resolved once.
- Not measured on Code Ocean yet: the next run's `templates found in ... s` will show it.

## Next version, model and pairing: Campbell cumulant, count and SVD statistics; parallel and cached pairing (2026-11-30)

**Why.** On the size-separated GFP copies, networks infer mean synaptic activity from second-moment excess variance alone, taking small events (sizes 0.25 to 1) into the baseline while over-correcting large sparse events.

**Added (all gated off by default in `ModelConfig`, warm-started by named part in `load_compatible`):**
- **Campbell cumulant channels (`--campbell_features`, 2 channels in `make_stats`)**: from $r_2 = \max(\text{fast\_rel}, 0)$ and $r_3 = \max(\text{fast\_skew\_rel}, 0)$ with $\delta = 0.05$, an event-amplitude proxy $\operatorname{asinh}(r_3 / \sqrt{r_2^2 + \delta^2})$ in photon-SD units and a skewness-gated mean-activity share $\operatorname{asinh}((\sqrt{\text{var\_ph}}/M) \, r_2^2 r_3 / (r_3^2 + \delta^2))$ (0 under photon noise and under symmetric motion with $r_3 \le 0$).
- **Sample-count channels (`--count_features`, 4 channels)**: $\log(n_{\text{fast}} / 1000)$, $\log(n_{\text{blocks}} / 16)$ and their validity flags.
- **Length-normalised shared-mode SVD channels (`--svd_features`, 5 channels)**: 8-frame 2x2-binned shared-mode regression weights $\tilde{w}_{p,j} = \text{weight\_ph}_{p,j} / \sqrt{\max(N_{\text{bins}}, 1)}$ and rotation-invariant shared-variance share $\sum_{j=1}^3 \tilde{w}_{p,j}^2$ (plus validity flag), read from `svd/` of `<stem>_REGSTATS-80Hz.h5` for recorded trials and rendered over the full field with exact 8-frame own and pair geometry (`svd_geometry_from_engine`) when requested for virtual trials.
- **Parallel and cached pairing**: `regmaps.find_statistics` and `virtualdata.find_templates` check trials across worker threads in deterministic order, and `code/run` passes `--pairing_cache` (validated by file size and modification time) so stage 2 reuses stage 1's pairing without reopening HDF5 mounts.

## S8: statistics-encoder network with GFP ground-truth copies, virtual trials and sub-pixel features; s8_ft is locked in (2026-12-03)

**In short.** Two full arms were trained from `s7_pre` on the three-kind curriculum (41-trial GFP control with nine injected-event copies, virtual trials rendered from the 30 training sensor sessions' raster layouts, and activity-masked real sensor exports): a control arm (`ctrl`, S7's deep architecture) and the upgraded encoder arm (`enc_v2`, adding `--stats_width 24` with Campbell, count and 8-frame shared-mode SVD maps, valid-frame branch masking, pre-convolution half-plane modulation, quiet-weighted surround pooling, sub-pixel alignment blur features, virtual sub-threshold and synchronous events, and `--mask_support` in Stage 2; PRs #64–#68). On the held-out GFP trials with known injected events (`tools/injection_invariance.py`, trials 4 and 5), `ctrl` nearly doubled `s7_ft`'s activity leak (`+0.310` vs `+0.174`), whereas `enc_v2` at Stage-2 step 800 (`s8_ft`) cut `ctrl`'s leak in half (`+0.161`), eliminated `s7_ft`'s 1.7% systematic baseline underestimation on uninjected GFP (`-0.14%` at sources, `-0.17%` at controls), tripled the 8-frame error reduction over the mean image on uninjected GFP (`-0.86%` vs `-0.27%`, `z_var = 0.996`), and cut spurious event-induced variance inflation threefold (`1.053` vs `1.153`). `s8_ft` (`enc_v2` Stage-2 step 800) is locked in as the current model.

**What changed before the runs (PRs #64–#68).**
- **Per-trial registration maps and Campbell / SVD features (#64):** `--stats_width 24` with `--campbell_features`, `--count_features` and `--svd_features` (21 map channels in all, `ModelConfig.spatial_reach` = 27 px).
- **Blind-spot branch and surround conditioning (#65):** `--mask_branch_inputs` zeroes discarded/NaN movie frames before temporal convolutions while supplying an explicit per-frame valid-observation channel; `--hp_mod_in` applies learned trial-map scale-and-shift modulation inside `HalfPlaneBranch` before spatial downsampling; `--quiet_pool_weight` down-weights active surround pixels ($1/(1 + \max(\text{fast\_rel}, 0))$) in `pooled_features`.
- **Sub-threshold virtual events and support masking (#66):** `--sub_rate_factor 0.5,0.5 --sync_prob 0.1` adds unannotated sub-threshold background release and synchronous bursts in virtual trials; `--mask_support` zeroes real-window loss on `mask/footprint_support` during Stage 2 so unfitted sub-threshold events at active synapses cannot pull the fine-tuned baseline up, leaving exact supervision to GFP and virtual windows.
- **Streaming inference and motion-blur covariates (#67, #68):** `StreamPredictor` (`predict-registered --fast`) supports all encoder and branch options; `load_registered` masks discarded frames out of `varFacDS`; `--subpixel_features` feeds frame-by-frame linear interpolation variance attenuation $[4 f_r(1-f_r),\, 4 f_c(1-f_c)]$ from `motionDSr`/`motionDSc` into both the baseline fusion and the `/sd` variance head (`docs/variance_and_interpolation.md`). Low-RAM 8-frame bin accumulation (`FrameEngine.register_8bins`, 2D-mask `svd_geometry_from_engine` caching and column-chunked `shared_modes_from_bins`) keeps peak GPU memory at 19.9 GB with 8 loader workers.

**Training runs (`ctrl` and `enc_v2`).**
- **Data:** the 30 training and 4 validation sensor sessions of S7 (`f0v3` exports, `giantreg` registration statistics, `f0layout` pulse/raster layouts), plus all nine injected-event copies (`base`, `sparse`, `busy`, `small`, `large`, `dense`, `dense_busy`, `small_busy`, `sync`) of the 41-trial GFP 847983 recording with trials 4 and 5 held out (`--gfp_holdout 4,5`). The 4 held-out sensor mice (`776270`, `810196`, `829704`, `876767`) were not attached during training.
- **Stage 1:** from `s7_pre`, `--shares gfp=0.4,virtual=0.6`, selecting on `gfp:1,virtual:1` (`ctrl`: 1,501 steps, `gfp+virtual_balanced = 0.9195`; `enc_v2`: 1,319 steps, `gfp+virtual_balanced = 0.8716`).
- **Stage 2:** from Stage 1's `best.pt`, `--shares real=0.5,virtual=0.25,gfp=0.25 --activity_mask --lr 1e-4`, selecting on `real:1,gfp:1,virtual:1` (`ctrl`: 1,700 steps, `0.9359`; `enc_v2`: 1,276 steps with `--mask_support`, `0.9052` at step 0 and `0.9199` at step 850, `gfp_mse8 = 0.9692`, `gfp_var_loss = 0.5412` vs `0.5570` in `ctrl`).

**Ground truth: GFP 847983 held-out trials 4 and 5** (`base` against `orig`, 4 trial-paths, 216 sources, 48 displaced controls, mean injected activity `+4.268%`; `tools/injection_invariance.py` and 8-frame MSE on `orig`):

| measure | s6_ft | s7_ft | ctrl | enc_v2_s1 | enc_v2_500 | **s8_ft (`enc_v2_800`)** | enc_v2_1200 | enc_v2_wise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline below truth, original at sources (%) | +2.183 | +1.692 | +0.753 | +0.297 | +1.930 | **−0.141** | +0.073 | +0.041 |
| baseline below truth, original at controls (%) | +2.190 | +1.691 | +0.626 | +0.116 | +1.676 | **−0.173** | −0.054 | −0.085 |
| baseline below truth, copy at sources (%) | +2.539 | +0.948 | −0.569 | −0.785 | +1.514 | **−0.826** | −0.978 | −0.836 |
| 8-frame error vs mean image, original all pixels (%) | −0.081 | −0.268 | −0.691 | −0.702 | −0.319 | **−0.864** | −0.892 | −0.818 |
| noise calibration `z_var` on original (`1.000` = exact) | 1.006 | 1.015 | 1.024 | 1.020 | 0.951 | **0.996** | 1.000 | 0.998 |
| leak: share of injected mean activity in baseline | −0.084 | +0.174 | +0.310 | +0.253 | +0.097 | **+0.161** | +0.246 | +0.206 |
| leak, least / middle / most active third | +0.38 / −0.26 / −0.32 | +0.52 / +0.08 / −0.03 | +0.61 / +0.27 / +0.09 | +0.53 / +0.22 / +0.06 | +0.43 / +0.04 / −0.13 | **+0.51 / +0.12 / −0.10** | +0.53 / +0.21 / +0.04 | +0.51 / +0.17 / −0.02 |
| following the events' time course | +0.005 | +0.005 | +0.005 | +0.004 | +0.004 | **+0.005** | +0.004 | +0.004 |
| control baseline change (%) | +0.013 | +0.019 | +0.032 | +0.026 | +0.026 | **+0.014** | +0.003 | +0.021 |
| predicted variance ratio (copy / orig), event frames | 1.146 | 1.153 | 1.127 | 1.094 | 1.034 | **1.053** | 1.063 | 1.074 |
| predicted variance ratio (copy / orig), quiet frames | 1.134 | 1.141 | 1.115 | 1.082 | 1.027 | **1.042** | 1.052 | 1.062 |

- **Mean baseline on GFP:** `s8_ft` removes the ~1.7–2.2% downward bias of `s7_ft` and `s6_ft` (`-0.14%` at sources, `-0.17%` at controls) and reduces 8-frame MSE relative to the mean image on every held-out trial-path (`-0.864%` mean vs `-0.268%` for `s7_ft`).
- **Activity leak:** without the statistics encoder, `ctrl` absorbed 31% of the mean injected activity (`+0.310`); `s8_ft` cuts that in half (`+0.161`, slightly below `s7_ft`'s `+0.174`). Small 1–2% events remain the hardest class (`+0.68` leak across models), while bright/frequent `>8%` sources are near zero (`-0.088`).
- **Predicted variance (`/sd`):** `s8_ft` tracks frame-to-frame sub-pixel alignment blur (`orig_z_var = 0.996`) while cutting spurious variance inflation at active sources threefold (`+5.3%` on event frames vs `+15.3%` in `s7_ft` and `+86.7%` under naive photon scaling).

**Held-out sensor evaluation** (8 sessions' `f0v3` exports: 4 held-out `776270, 810196, 829704, 876767` and 4 validation `878030, 794237, 834788, 804730`, 192 windows per session and kind; `tools/trusted_scores.py`, mean over all 8 mice; simulated kinds of `simulate.py` carry no registration-statistics maps, `flags = 0`):

| measure | s6_ft | s7_ft | ctrl | **s8_ft (`enc_v2_800`)** | enc_v2_wise |
|---|---:|---:|---:|---:|---:|
| real labeled pixels outside footprints, error (%) | −2.42 | −2.64 | −2.95 | **−2.40** | −2.57 |
| real background pixels, error (%) | −0.77 | −0.76 | −0.88 | **−0.83** | −0.78 |
| activity-free sims (`flags=0`): footprints / labeled / background | −35 / −38 / −23 | −39 / −41 / −30 | −41 / −44 / −4 | **−39 / −31 / −28** | −41 / −34 / −29 |
| dim activity-free sims (`flags=0`): footprints / background | −22 / −22 | −24 / −29 | −25 / +12 | **−30 / −23** | −33 / −25 |
| bias (%): real labeled / real background | +1.71 / +1.05 | +1.23 / −0.04 | +0.52 / −0.73 | **−0.61 / −2.05** | +0.16 / −2.10 |
| bias (%): activity-free / dim activity-free | +2.00 / +2.70 | +1.39 / +2.19 | +0.56 / +0.84 | **−0.03 / +0.14** | +0.27 / +0.60 |

- On `lab real`, `s8_ft` beats `s7_ft` in 4 of 8 mice (2 of the 4 held-out test mice, `810196` and `829704`, and 2 of the 4 validation mice, `878030` and `804730`; paired difference `+0.24` pts), beats `s7_ft` on `bg real` (`-0.83%` vs `-0.76%`) and dim activity-free support (`-29.98%` vs `-24.17%`, where `ctrl` degraded background to `+11.98%`), and eliminates the activity-free low-count bias (`-0.03%` and `+0.14%`). Quiet-frame calibration on the 4 held-out sensor mice is `z_var = 0.972`.

**Locked in (2026-12-03): `s8_ft`** = `enc_v2` Stage-2 step 800 (`slap2_f0_s8_ft.pt`, 2,180,322 B, 507,276 parameters, sha256 `c7b17ed845d92c5aa5ffe79db7b815c80d65c6e210c35793a31dba1e9b48df22`, published on GitHub release `s8_ft`). `s7_ft` and `s6_ft` remain available by name.

## S9: events injected by the loader on GFP fields (`gfpinj`) and their parity with the stored copies (2026-12-19)

S9 plan 1b (`pr_descriptions/slap2-F0-network_s9-plan.md`): stored injected copies stay on the held-out GFP sessions (QC, integration tests, evaluation); the training fields get their events from the loader. Code only; no compute released.

- **What a loader copy is** (`slap2_f0/gfpinject.py`). Frames are an exact linear map of the raw samples, so a copy with events injected into the raw samples is, on the original's registration, the original registered movie plus the engine's frames of the events' photons. The events are the injection tool's: Gaussian footprints (sigma 1.33 px, zero beyond 4 sigma) evaluated at each sample's registered position on its line, sizes over the frame-peak share (`keep`, 0.59; the 847983 copies calibrated 0.55-0.64 per source), the indicator's 24 ms decay, a Poisson number of photons of `raw_per_photon` raw counts each (`photons tool`; `model` draws the recording's pulse model instead). Sources go on labeled pixels 5 px from the field's edge and `min_separation_px` apart; onsets are a renewal process with a 0.1 s dead time and a common share (`sync`). Every rendered trial draws one of the nine `gfp_copies` designs.
- **Maps.** `recompute`: registration's definitions (`trialmaps.trial_maps`) on the injected movie over the whole trial at the window's pixels, with the statistics file's geometry terms and gain curves; the shared-mode weights by regressing each pixel's 8-frame means on the file's own time courses, over the 8-frame photon SD at the new mean. `cumulant`: the events' moments added to the file's (exact for the mean and the shared-mode weights, the variance up to the realised cross term 2 cov(original, events)). Without events both reproduce the 847983 statistics files to float32 rounding (all maps of a trial-path box, both paths).
- **Rendering checked against a stored copy.** The noiseless render of a stored copy's own events (its truth file) on the original registration against that copy's exported `activity_expected`, on trial-paths whose two registrations coincide (`small` P1T4, `base` P1T5, `sparse` P2T4; 48 x 48 px boxes over the whole trial): correlation 0.9996-0.9998, sums 0.984-1.000 of the export's, aligned to the frame (lag +-1: 0.90). The drawn photons: sums 0.99-1.05, the noise about the expectation 0.95-1.11 of the export's.
- **Cost** (847983, one 102 x 102 px box over a 2254-frame trial, CPU): 3 s for the events, 4 s reading the box, about 3 s for the maps: about 10 s per rendered trial, cut into `--gfpinj_per_trial` windows (default 4). A field's whole-trial quantities (discards, valid pixels, mean image, variance, variance factor, gain) take 25-55 s once and are cached (`--gfpinj_cache`). The probe should measure the loader's throughput with the training workers.
- **Training** (`--shares gfpinj=...`, `--gfpinj_root`, `--gfpinj_layouts`, `--gfpinj_holdout`, `--gfpinj_designs`, `--gfpinj_design_weights`, `--gfpinj_photons`, `--gfpinj_maps`, `--gfpinj_keep`, `--gfpinj_per_trial`, `--gfpinj_discards`): the target and `noisy` are the original recording, every valid sample weighs 1 (trial ends included), the held-out trials give the `gfpinj` validation set. Off unless named in `--shares`.
- **Parity tool** (`tools/inject_parity.py`): `make` writes a loader copy of each stored copy's events on the held-out trial-paths (movie, the original's alignment file, a statistics file with the injected maps, a truth file), `maps` compares the maps' change at the sources (each copy on its own grid) with paired bootstrap intervals, `compare` runs `injection_invariance` on both copies against the original with network baselines and pairs the leak (overall and by size class), the injected activity and the noise ratios source by source. A second photon draw of three copies (`--seed 1`) is the photon-noise reference. First result, `small`, trial 4, both paths (120 source windows), the maps' change at the sources loader / stored: mean 0.994, var 1.012, slow_rel 1.019, fast_rel 0.996, fast_skew_rel 0.964 (paired intervals hold 0), var_ph 1.036 (+0.08 [+0.04, +0.13] of +2.27); the shared-mode maps change by 1e-4-1e-3 in both, where the stored copy's controls move as much (its modes are its own registration's).

## S9: the paired injection-invariance loss (2026-12-19)

S9 plan 2a-2b. Code only; no compute released.

- **What it adds** (`--pair_w_mu`, `--pair_w_var`, both 0 by default; they need the `gfpinj` kind). A `gfpinj` item carries its original window (`pair_movie`, `pair_mean_image`, `pair_var_map`, `pair_<map>`: the statistics file's maps); other kinds in the batch carry `pair` 0 and zeros (`mixdata.fill_pairs`). The step runs the model on the paired items' originals without gradients (`train._pair_losses`) and adds `pair_w_mu` x mean_w[(mu_inj - mu_orig)^2 / photon variance] (the baseline loss's weight, so 1 is as strong as the baseline loss) and `pair_w_var` x mean_w[(log var_inj - log var_orig)^2] (dimensionless, uniform weights as the noise loss), over the loss voxels where both windows have data.
- **Why it can see a 1% leak.** Today the leak is learned through a target with the full photon noise. The two windows share every photon of the recording, so their difference has none: a baseline that takes up 0.5-1% of a small event's activity shows as a difference far above zero.
- **Cost.** One more forward pass per paired item, without activations kept (no gradient): about 1.5-2x the forward cost of a GFP item, less than a second full step.
- **Blind spot.** The original's path is the model's own forward on other inputs; `code/tests/test_pair_loss.py` perturbs the original window's hidden samples (every pixel of the 2 x gap + 1 frames around an output frame) and finds that frame's outputs unchanged to float32 rounding (the window statistics' cumulative sums take the hidden frames in and out), while a visible sample moves them; on the same path with gradients, the hidden samples' gradients are exactly 0.
- **Validation.** On paired windows (the `gfpinj` set with the loss on): `pair_mu`, `pair_var`, `pair_leak` (the baseline's change over the injected activity at the footprints: the window version of `injection_invariance`'s leak) and `pair_vratio` (predicted variance with over without the events at the footprints). These can select arm B and C checkpoints alongside the held-out copies.

## S9: session-level statistics maps (2026-12-19)

S9 plan 3a. Code only; no compute released.

- **What the model reads** (`--session_maps`, `ModelConfig.session_maps`, off by default). The statistics encoder gets a part of its input of its own, `session`, with the trial parts' channels (base, Campbell, counts, shared modes) made by `make_stats` from the session's maps (`sess_<map>`, with `sess_mean` as their mean image). `load_compatible` matches the encoder's input by part, so a checkpoint without the part (s8_ft) loads with its weights at zero and the model computes exactly what the checkpoint did, whatever the session maps (`test_sessionmaps.py`).
- **The session maps** (`slap2_f0/sessionmaps.py`). For a trial's statistics file, the files beside it of the same epoch and path are its session. The trials' registered grids lie up to about 1.7 px apart (847983: trial shifts 0-1.7 px; 780125: 0-1 px), so each trial's maps are moved onto the first trial's grid by the shift that aligns the two mean images (phase correlation of the high-passed images with a parabolic sub-pixel peak; recovered to 0.08 px on synthetic shifts up to 3.6 px), pooled there and moved onto the trial's grid. Pooling: the normalised maps, `var_ph`, `svd_var_share` and `mean` weighted by each pixel's valid frames; the counts summed (what the session maps rest on); the shared-mode weights as the root of the weighted mean of their squares (each trial's modes have their own sign and order). The maps contain the output frame with weight 1 / (the session's frames), like the trial maps.
- **Every path reads them the same way.** `trialmaps.read_maps` serves `sess_` names, so the real and gfp kinds (`regmaps.export_maps`, which also scales `sess_mean` and `sess_var_ph` into the export's units), the loader's fields, `predict-registered` (both engines; a test changes only another trial's statistics and the trial's baseline moves; the stream engine agrees) and the stream-engine parity test (a session-maps model) all go through it. A virtual trial is a session of one trial (its own maps; shared-mode weights sign-free).
- **With loader injection** the session maps must take the events (`--gfpinj_session`). `fixed` (default): a session's sources are fixed (`placements` 4 per session and design, one drawn per rendered trial) and every trial has events of its own, as synapses are fixed and active through a session; every trial's maps change alike in expectation, so the session maps take the rendered trial's whole change. `cumulant`: only the rendered trial has events, so they take one over the session's trials of the change. Counts do not change; shared-mode sizes take the change of the squares. Both are first-order (the maps are ratios of moments); the parity tool's maps comparison bounds what that leaves for the trial maps.
- **Cost.** A session's maps are pooled once per process (an LRU of 16 sessions), then shifted per trial; reading the statistics files (5 MB each) is the cost: about 40 files for a 20-minute session cut into 30 s trials.

## S9: context across the cuts of continuous recordings (2026-12-19)

S9 plan 3b. Code only; no compute released.

- **Which ends are cuts** (`code/slap2_f0/cuts.py`). In the trial table, trials t and t + 1 of a path are a cut of one acquisition when they read the same recording file and the next starts where the trial ends (`slap2_info/first_line` within a line of `last_line`; the builder repeats the boundary line, WISC: 136865 -> 136865). Recordings of a file per trial (`-TRIALnnnnnn.dat`, every f0v3 session and 847983) start each trial at line 1 and keep their real boundaries.
- **Grids.** Each trial is registered alone; contiguous trials' grids lie 0.3-1.4 px apart on WISC_TEST_REC. The brain does not jump at the cut, and registration reads the raw raster at `i - margin + motion`, so the offset is the difference of the two registrations' frame shifts across the cut (medians over 8 frames): on WISC DMD2 T2 -> T3, (-1.46, +0.08) px from the motion against (-1.43, -0.13) from aligning the mean images. The neighbour's frames are moved onto the trial's grid by it (bilinear), with their own motion discards and the trial's valid pixels.
- **Prediction** (`predict-registered --through_cuts`, off by default; both engines): the neighbours' frames next to the cut (the temporal reach) before and after the trial's own; the trial's mean image, variance, variance factor and maps stay its own (a per-frame variance factor takes the trial's mean factor on the neighbours' frames); the outputs are cropped to the trial's frames, and the file records the sides read through (`through_cuts`). Tests: beyond the cut's reach the baselines are those without the option (float16 rounding), the last frames change, the stream engine agrees with the tiles, a file per trial changes nothing.
- **Training** (`train --through_cuts`, the `gfpinj` kind): a window that runs past a cut reads on into the neighbour's original frames, without events and with the neighbour's recording as their exact target; at a real boundary it runs into missing frames as before. The exported kinds (real, gfp) are recordings of a file per trial; an export of a continuous recording (f0v4) would need the same, with the neighbours' exports.
- **Cost.** 2 x reach (263 frames each side for s8_ft) more frames through the network per trial-path: about +23% on 30 s trials, +4% on 3 min ones; the neighbours' focus discards come from their alignment files (or are computed from their movies). The stream engine still forms outputs on the context frames; skipping them would recover most of the cost (a follow-up).
- **Still to do for SILo.** `giant silo --f0-ckpt` (GIAnT-Python's `predict_baselines`) passes a fixed command line; to read through cuts there it must pass `--through_cuts` (and SILo's trial table).

## S9: do the maps tell the network the sampling at 29-49 Hz raster rates? (report, 2026-12-19)

S9 plan 3c: check before building a samples-per-frame map. Nothing is built: the check passes on the data at hand; the direct test waits for the December GFP fields' QC intake.

- **Where the sampling enters.** A frame value's photon variance per unit of its mean depends on how many samples the 80 Hz kernel weighs, which the raster rate sets (at 35.5 Hz a pixel is sampled every 28 ms, about 1-2 samples in a frame's kernel; at 164 Hz about 6). The network reads it three ways: the trial's `gain` (absolute: photon variance per unit mean of a frame value), `varfac` (registration's `varFacDS`, per pixel, relative to the trial's median) and the `var_ph` channel (`log(var_ph / (gain x mean))`, per pixel, relative). The count maps (`n_fast`, `n_blocks`) count frames, not samples, and do not carry it.
- **What s8_ft was trained on.** The virtual kind rendered through 68 sensor-session layouts (34 sessions x 2 paths of `f0layout_*`): raster rates 13.3-164 Hz, median 59 Hz, 15 of them in 29-49 Hz. The GFP kind: 847983 at 35.5 Hz (DMD1) and 164 Hz (DMD2). The December GFP fields (29.2-48.8 Hz) lie inside that range.
- **s8_ft on 847983's held-out original trials 4-5** (GFP: the movie is the truth; s8_ft with `/sd`, focal-shift discards, 2 s ends left out; 50 and 52 million samples): DMD1 (35.5 Hz) z_var 1.000, z_mean -0.001, bias -0.16% of the movie; DMD2 (164 Hz) z_var 0.988, z_mean -0.002, bias -0.19%. A 4.6x difference of raster rate leaves the noise calibration and the bias where they are.
- **Still to do** with the intake's s8_ft baselines of the four new sessions: bias and z_var by path against the raster rate (41.9/33.8, 29.2/30.9, 45.3/32.8, 48.8/42.1 Hz), as above. A samples-per-frame map only if z_var or the bias moves with the rate there.

## Mask widening: 2 decay constants for iGluSnFR4f, 3 for iGluSnFR4s (2026-12-24)

The export's activity mask runs from each frame whose fitted activity exceeds 3 source-noise SDs (sigma) to 2 decay constants later, plus 6 shared 80 Hz frames (75 ms) on both sides. The 75 ms do not scale with the indicator: the mask ends 5.1 decay constants after the last event frame at 24 ms (iGluSnFR4f) and 2.5 at 153 ms (iGluSnFR4s).

- **Simulation** (the exporter's own `temporal_mask`, 30 events/min, mean size 15 sigma, one source): leftover activity in the first unmasked frame, its mean over the unmasked frames, and the share masked.

| indicator, widening | first frame (sigma) | mean (sigma) | masked |
|---|---|---|---|
| iGluSnFR4f, 2 | 0.016 | 0.0013 | 11% |
| iGluSnFR4f, 3 | 0.007 | 0.0012 | 12% |
| iGluSnFR4s, 2 | 0.236 | 0.0185 | 29% |
| iGluSnFR4s, 3 | 0.086 | 0.0073 | 34% |
| iGluSnFR4s, 4 | 0.032 | 0.0034 | 39% |

  Sigma is 0.18-0.50 of F0 at the median source (three recordings, by path). At 0.25, iGluSnFR4s leaves 6% of F0 in the first frame at 2 constants, 2% at 3 and 0.8% at 4.
- **Real iGluSnFR4f** (10 trial-paths of 5 f0v4 sessions, movie against each pixel's quiet level, footprint pixels): about 1% dF/F remains just outside the mask, equally before and after the events (after minus before -0.001 +- 0.002 in the first two frames), so it is small neighbouring events and not decay. A third constant would not remove it.
- **Rule.** iGluSnFR4f stays at 2; iGluSnFR4s takes 3. `--mask_widen_tau 3` (`train`, `evaluate`) widens the export's mask forward when it is read; no re-export. The result holds the mask made at 3 and is at most 2 frames longer, since the exporter widens at 200 Hz before it rounds to 80 Hz frames. Masks can only be widened, and only those that record how they were made. With `--mask_support` the footprints carry no loss at all, so the widening acts on the 1 px margin around them.
- **To check:** the before-and-after comparison on the real iGluSnFR4s exports, whose decay may not be one exponential of 153 ms.

## Faster rendered windows and shared loader caches (2026-12-24)

The fifth S9 probe (arm C's settings, L40S machine with 16 vCPU) spent its time on the loaders: 26 minutes per validation of 8 windows per set, and 225 of the first step's 241 s waiting for data. Timed on the workstation with 847983 (2242 frames x 804 x 382 px, 2 channels), one thread:

| part | before | after |
|---|---|---|
| an injected window that needs a new render (`gfpinj`, `--gfpinj_svd full`) | 90 s | 29-32 s |
| the focal-shift statistic of one trial-path | about 60 s | 13-16 s |
| a field's first visit (its summary) | about 100 s | about 70 s, and less for the trial's other path, which reads the statistic back |

- **Render.** Events cover a small part of a field, but their frames were formed over all of it (37-41 s). `FrameEngine.reached` finds the registered pixels that any nonzero raw sum reaches, and `add_registered` forms the frames there alone. Slots without events are skipped in `pixel_sums`, and the 8-frame sums run frame by frame. Two windows of 847983 are bit-identical to the ones before (51 fields each).
- **Field summary.** Pages are read directly, a chunk is read once instead of twice where its pixels with data fit in 1 GB, and the fit's sums are the template's less the missing pixels'. The summary of E1T1DMD1 is bit-identical. The statistic now equals GIAnT-Python's to rounding (tested to 1e-9), not to the bit; the discards are equal.
- **Shared cache** (`diskcache`, `--gfpinj_cache`). Each worker aligned and pooled a session's trials for itself, and the validation loaders start new workers for every set. The sessions' maps and the focal-shift statistics are now files that all workers read. `--fill_cache N` makes all of them, and the fields' summaries, before training (`--fill_minutes` limits it; the windows make the rest); `--cache_from` starts from an earlier run's.
- **Validation.** `--val_per_trial N` cuts N windows from a rendered trial (before: one batch, so with `--batch 1` a whole-field render per window). It changes which windows are scored, so runs to be compared need the same value. `--val_cache DIR` keeps the rendered windows after the first validation. The log gives the seconds per set.
- **Threads.** `code/run` sets `OPENBLAS_NUM_THREADS=1` for training: with 16 threads a render was no faster on the workstation, and every loader worker would start its own.
- **On Code Ocean** (probe 6, 16 vCPU, arm C's settings): 348 fields and 20 sessions' maps in 20 min on 16 processes, later validations 35 s, 4.2 s per training step when the data are ready. The first validations still took 12-13 min and training still waited (up to 556 s in 4 steps), for the virtual trials: 227 s for 8 virtual windows against 35 s for 8 injected ones.

## Faster virtual trials (2026-12-24)

With the shared-mode maps on, a virtual trial forms the whole field, for three windows. Timed on the idle workstation, one thread, old and new code in turn:

| trial | grid, frames | before | after |
|---|---|---|---|
| 885235 E1T9DMD1 | 420 x 748, 1495 | 69 s | 13 s |
| 780125 E1T6DMD1 | 320 x 845, 2253 | 192 s | 39 s |

Peak memory of the larger one: 7.5 GB before, 6.6 GB after. (The 15-23 times in the first commit's message compared runs under different load.)

- **Scene and sources** (`FrameEngine._show`). All slots of a scan line are sampled at once, so they look the same whole-pixel step away with the same bilinear weights: a line's samples are a matrix product instead of four lookups per sample. Raw pixel sums are sparse products.
- **Only what is used.** The noise-free frames are formed from the slots that the window's box needs (`slots_of`); the 8-frame means (`register_8bins`) and the variance factor's reference (`mean_varfac`) at the pixels with data, about 6-14% of the grid.
- **Gain curves** go 64 slots at a time, which fit in the processor's cache.
- **Noise scale of the shared-mode maps.** Virtual trials worked out the photon SD of an 8-frame mean from the raster (`svd_geometry_from_engine`). They now take it from the statistics file's `sigma8_ph` (`stored_svd_geometry`), as injected windows do. **This changes the maps' scale:** the two differ by a factor that is nearly constant over a field (quartiles within 0.5%): the file's variance was 1.11 times the raster's on a compensated GFP trial with matching files, 0.94 on 885235 with an uncompensated layout. The files are version 1 of the statistics, whose frame pairs ignore the change of reference (GIAnT-Python#162), and `svd_geometry_from_engine` leaves such pairs out. Real and injected windows are divided by the file's value, so virtual ones now are too.
- **Check.** Against the code before, same seeds: movies, variance factors and the other maps equal, noise-free frames to rounding; on 780125, 4 in a million movie values differ (a photon draw that rounding tips over).

## Branches at the pixels that carry data only (`--sparse`, 2026-12-26)

Prediction is the longest step of the pipeline, and the network takes 86-97% of it on the T4. The stream engine computed its branches on rectangles that hold 7 to 10 pixels per valid one. `--sparse` (`code/slap2_f0/sparse.py`) computes them on lists of the pixels that carry data, about 1.2 per valid pixel, and gives the fusion the same inputs.

Same command (`--fast`) with and without it, `s8_ft`, 80 Hz, seconds in the network:

| GPU | trial-path | frames | valid px | rectangles | `--sparse` | ratio |
|---|---|---|---|---|---|---|
| T4 (Code Ocean) | 776270 E1T20DMD1 | 1933 | 49416 | 197 | 102 | 1.9 |
| T4 (Code Ocean) | 776270 E1T20DMD2 | 1933 | 40467 | 165 | 78 | 2.1 |
| 4060 Ti 8 GB | 889332 E1T1DMD1 | 1385 | 25607 | 76 | 25 | 3.1 |
| 4060 Ti 8 GB | 889332 E1T1DMD2 | 1385 | 16079 | 61 | 14 | 4.5 |
| 4060 Ti 8 GB | 776266 E1T2DMD1 | 1932 | 31995 | 95 | 39 | 2.4 |
| 4060 Ti 8 GB | 776266 E1T2DMD2 | 1932 | 30237 | 145 | 34 | 4.3 |
| 4060 Ti 8 GB | 847983 (GFP) E1T1DMD1 | 2242 | 13288 | 72 | 20 | 3.7 |
| 4060 Ti 8 GB | 847983 (GFP) E1T1DMD2 | 2242 | 13476 | 80 | 18 | 4.5 |

- **By part.** The first version of this section said that the past and same-frame branches were slower on lists on the T4. That came from timers that did not wait for the GPU. With synchronized timers on 600 frames of E1T20DMD1, lists take 28.8 s and rectangles 69.0 s; the shares are in the next section.
- **Outputs.** Missing values are the same, and the mean ratio is within 1e-5 of 1 for the baselines of all eight (2e-5 for the SDs). The T4 runs used commit dc01aac; after the review's fixes the 4060 Ti gave the same times (25.0, 13.8, 40.1 and 34.6 s). Values differ by a float16 step (0.1%). More than 0.2% occurs only in a few values in a hundred million, the largest where the baseline is close to zero (0.0015 against 0.0018 photons).
- **Memory.** The lists keep every imaged pixel's state and stored branch outputs on the GPU at once, where the rectangles did about one of 23 at a time, so the peak is higher: 10.5 GB on the T4 (4.7 before), 3.7-5.2 GB on the 4060 Ti (1.9-3.4 before). Part of it was the chunk length, which grew into the free memory without a gain in speed: 256 frames took 88.1 s and 10.7 GB, 32 frames 87.3 s and 9.1 GB. Chunks are now at most 32 frames (`sparse.MOST_FRAMES`).
- **Not faster:** checkpoints whose inputs are not masked at missing pixels (`s7_ft`, `s6_ft`) stay on the rectangles.

## A cheaper network at 80 Hz, and training on motion steps and false-source places (2026-12-27)

**Where the time goes.** T4, `--sparse`, `s8_ft`, 600 frames of 776270 E1T20DMD1 (49416 pixels), 27 s in layers:

| part | s |
|---|---|
| half-planes (same frame) | 8.5 |
| past branch | 5.8 |
| future branch | 5.8 |
| pooled box sums | 3.3 |
| fusion | 2.8 |
| set-up | 0.7 |

About half of the half-planes' time is in their two full-resolution blocks. Reading (31 s) and writing (33 s) a whole trial of 1933 frames run beside the network, so about 35 s a trial is the floor for a faster network.

**What can go.** `s8_ft` with parts removed and no retraining, on a held-out GFP trial (847983, trial 4, path 1). Shown: change of F0 (RMS, %), and the error that the whole field shares in the frames 0 to 2 after the 20 sharpest motion steps (0.5-1.2 px; %, constant offset removed; photon noise alone gives 0.9%):

| network | F0 change | shared error after steps |
|---|---|---|
| `s8_ft` | - | 1.39 |
| whole network at 40 Hz | 0.85 | 1.46 |
| whole network at 20 Hz | 2.40 | 1.55 |
| past and future branches at 40 Hz | 0.43 | 1.38 |
| past and future branches at 20 Hz | 0.88 | 1.40 |
| half-planes without full-resolution blocks | 0.13 | 1.41 |
| no half-planes | 0.44 | 1.50 |
| no pooled surround | 0.68 | 1.68 |
| no past branch | 1.04 | 1.39 |
| no future branch | 1.50 | - |

A baseline at a lower rate cannot follow a sharp motion step, and the error is shared by all pixels, so it would appear as synchronized activity. The parts that read the same frame (half-planes, pooled surround) carry the steps; the past and future branches do not. So:

- **`arm_rate` 2** (`slap2_f0.lowrate`): only the past and future branches run on means of two frames, and their outputs are interpolated. Everything that reads the same frame, the fusion and the baseline stay at 80 Hz. No frame inside the blind gap is read.
- **Half-planes without their two full-resolution blocks** (`--hp_full_res_blocks 0`, `--init_skip_hp 2` to start from a network that has them).
- **Pooled sums from one integral image per frame** instead of one per tile (`sparse.PooledSums`): the same values (RMS difference 1e-6).

**Training emphasis**, all for the next networks (iGluSnFR4f and iGluSnFR4s):

- `--step_weight`: frames at sharp motion steps weigh more. The weight depends on the motion only, not on the movie's values, so it does not bias the baseline.
- `--pooled_loss`: the squared sum of the residual over a window in one frame (`1x48`), or over a source-sized block for some frames (`4x3`), over its photon variance. An error that many pixels share is small at every voxel and large in the sum, as it is in an extracted trace. Large blocks count only for virtual trials, whose target is free of noise. With a movie as the target, a prediction that reads other pixels of the same frame could add their photon noise to cancel the sum (for a 48 x 48 window that costs 1/2304 of the noise variance per voxel), and the baseline would follow the noise that a frame's pixels share. So for GFP and injected GFP a block has to lie within the blind spot of each of its voxels, with a margin for the reach of the noise: at most 4 frames and 3 pixels for `s8_ft`'s gap and box (`train.pooled_kinds`). That reach: a frame weighs the samples by exp(-|dt| / frame period), which gives noise correlations of 0.74-0.85, 0.41-0.54, 0.20-0.26, 0.09-0.11, 0.04-0.06 and 0.02 between frames 1 to 6 apart, for raster rates of 29 to 160 Hz; measured on GFP 847983 (movie minus its local mean, two trial-paths): 0.71-0.73, 0.33-0.36, 0.11-0.13, 0.03. Between pixels 1, 2 and 3 apart: 0.3-0.4, up to 0.07, about 0.01.
- `--gfpinj_spots`: places on the GFP recordings where extraction found a false source, or came close to it (the largest maxima of its activity map). They count at every time of every trial: choosing the frames in which something was detected would choose bright noise and pull the baseline up. The places come from the two training sessions only (895958_2026-12-16 and 890919_2026-12-15), not from the held-out ones.

### Results: the cheaper network is as good as the full one, the emphasis does not help (2026-12-27)

Two networks of the new design, trained on the same data from the weights of `s8_ft` (stage 1: 1800 steps of injected GFP and virtual trials; stage 2: 1400 steps with real recordings; 4.6-4.7 h each on an L40S): `fast0` without the emphasis (commit c5739b4), `fast` with `--step_weight 2 --pooled_loss 1x48=0.1,1x12=0.2,4x3=0.2,8x3=0.1` and a quarter of two GFP sessions' windows at 66 places (`--gfpinj_spots`, weight 5; commit 0e9a330). Last checkpoint of stage 2 (step 1400) of each. A2 is the full design on the same data (S9, step 1380). Stage 1's best checkpoint of `fast0` had the best selection score but is 0.5-0.7% low and worse at motion steps, so the selection score was not followed.

Held-out GFP recordings of two mice (890919_2026-12-16, `g890`; 895958_2026-12-15, `g895`; the same mice's other days were in the training), 20 trial-paths each, `injection_eval`. Each cell: g890 / g895.

| | `s8_ft` | A2 | `fast0` | `fast` |
|---|---|---|---|---|
| 8-frame F0 error, % of the mean image's | 99.96 / 99.31 | 99.74 / 99.07 | 99.75 / 99.10 | 100.03 / 99.46 |
| movie minus F0, % of the movie | -0.05 / -0.08 | +0.28 / +0.44 | +0.20 / +0.33 | +0.25 / +0.45 |
| injected mean that F0 takes up, all sources | 0.24 / -0.03 | 0.19 / -0.05 | 0.20 / -0.04 | 0.01 / -0.24 |
| the same, sources with 2-4% injected | 0.42 / 0.28 | 0.34 / 0.19 | 0.36 / 0.19 | 0.20 / -0.03 |
| the same, small frequent events (`small_busy`) | 0.95 / 0.92 | 0.93 / 0.90 | 0.93 / 0.91 | 0.93 / 0.89 |

Around the 200 sharpest motion steps of each recording (10 trial-paths; median 1.3 px, largest 3.1 px), frames 0 to 2 after the step:

| | `s8_ft` | `fast0` | `fast` |
|---|---|---|---|
| excess variance of 5 x 5 pixel sums, % of the photon noise, minus `s8_ft`'s (95% interval over trials) | - | -0.05 [-0.14, 0.02] / -0.03 [-0.24, 0.12] | +0.17 [0.05, 0.32] / +0.64 [0.25, 1.13] |
| RMS of the error that the whole field shares, % (photon noise alone: 0.87 / 1.09) | 1.27 / 1.71 | 1.21 / 1.65 | 1.42 / 1.93 |

- **`fast0` keeps the quality:** lower F0 error than `s8_ft`, weak injected sources taken up less at about 80% of them, motion steps equal within the noise and the shared error a little smaller.
- **The emphasis does not help.** `fast` takes up less of the injected activity (below zero at `g895`: its F0 falls where there is activity), but its F0 error and the error the field shares are larger, at motion steps too. One training run each, and the parts of the emphasis were not tried one by one, so which part does it is not known. The next networks are trained without it.
- **Source extraction** (`giant silo`, GIAnT-Python 3640b01) with the baselines of `s8_ft`, A2 and `fast0`: 3 false sources each on the two recordings, all injected sources found. The same injected events (2600-5400 per size and set) come out smaller with `fast0` by 3.1 / 1.3% of the true size at size 0.25, 1.2 / 0.6% at 0.5, 0.7 / 0.3% at 1 and 0.1-0.3% above, which is towards the truth (small events come out too large on average). Events found: 1 point fewer at sizes 0.25 to 1, and as many fewer by chance.
- **Speed.** T4, 776270_2025-01-07 E1T20 (1933 frames, both paths), same code (886321a) and options (`--fast --prefetch 2`): network 166 s for `s8_ft`, 108 s for `fast0` (97 -> 67 s and 69 -> 42 s); 362 s with the rectangles before `--sparse`. The whole prediction took 247 and 186 s. Reading (17-35 s a path) and writing (19-34 s) run beside the network and are now of the same order. Peak GPU memory 9.1 and 8.8 GB. On the local 4060 Ti (847983, one path): 31 -> 19 s.

**Real iGluSnFR4f recordings** (`slap2-f0 evaluate`, kinds `real`, `free` and `freedim`, 96 windows per session and kind; the four held-out mice 776270, 810196, 829704, 876767 and the four validation mice 878030, 794237, 834788, 804730, one session each; `tools/trusted_scores.py`, mean over the 8 mice). Errors are 8-frame errors against the mean image's (lower is better); a positive bias means that F0 is below the target.

| | `s8_ft` | A2 | `fast0` |
|---|---|---|---|
| real labeled pixels outside footprints, error (%) | -2.80 | -3.69 | -3.45 |
| the same, held-out mice / validation mice | -1.54 / -4.06 | -2.60 / -4.78 | -2.37 / -4.52 |
| real background pixels, error (%) | -0.65 | -0.88 | -0.83 |
| bias (%): real labeled / real background | -0.62 / -2.13 | +0.42 / -1.51 | +0.12 / -1.67 |
| activity-free simulations, error (%): footprints / labeled / background | -34 / -34 / -27 | -30 / -29 / -8 | -31 / -30 / -8 |
| dim activity-free simulations, error (%): footprints / background | -27 / -23 | -12 / +3 | -16 / +3 |
| bias (%): activity-free / dim activity-free | -0.02 / +0.20 | +0.76 / +1.83 | +0.59 / +1.41 |

- **Real pixels:** `fast0` has a lower error than `s8_ft` in 7 of 8 mice at labeled pixels (mean 0.65 points; 776270 is 0.35 points worse) and in all 8 at background pixels. It gives up 0.24 points of A2's gain at labeled pixels (A2 better in 7 of 8). At footprint support, where the target rests on GIAnT's activity fit, the error is -3.96% against -2.94% for `s8_ft`, better in 7 of 8 mice.
- **Simulations without activity:** `fast0` is worse than `s8_ft` at background pixels and in dim footprints, as A2 is. These simulations carry no registration-statistics maps. Real pixels do not show the loss: in the dim half of the held-out GFP recordings `fast0`'s error is lower than `s8_ft`'s (99.87 against 100.05% in `g890`, 99.79 against 99.96% in `g895`), and so it is at the background pixels of the 8 sensor recordings. Whether the missing maps are the reason was not tested.
- The simulated windows of `fast0` have another noise draw than those of `s8_ft` and A2 (scored in a separate group); between the draws the mean image's error differs by about 1% in most mice and by 5% in one, against 24-38% higher errors of `fast0` than of `s8_ft` at background pixels. The real windows are the same for all three.

### Do the virtual trials match real recordings, and what else can go? (2026-12-27)

**Which simulations are trained on.** Virtual trials (`virtual.py`) are half of the windows of stage 1 and a quarter of those of stage 2. The activity-free simulations in the tables above come from the older template simulator (`simulate.py`), which the S9 networks were not trained on.

**The match, again.** The settings of the virtual trials were fitted to one GFP mouse (847983, 2026-11-29). Compared now, with S9's training settings, on 14 trial-paths of 7 recordings (2 other GFP mice, 5 sensor mice), two 96 x 96 px windows each: one real window against one virtual trial drawn from the same trial-path's layout, mean image and statistics.

| | real | virtual |
|---|---|---|
| GFP, area of the classifier (0.5: not distinguishable; 847983 in November: 0.55) | 0.76 | |
| sensor, the same, labeled pixels outside footprints / background | 0.65 / 0.56 | |
| GFP, labeled pixels: `slow_rel` / share of the shared modes (medians) | 0.32 / 0.062 | 0.16 / 0.026 |
| fast variance over photon noise, one pixel: GFP / sensor | 0.96 / 0.98 | 0.96 / 0.96 |
| the same, sum of 5 x 5 px | 2.5 / 2.7 | 2.3 / 2.3 |
| the same, sum of the window's labeled pixels | 7.5 / 5.5 | 2.6 / 2.7 |

- **Single pixels match; what neighbours share does not.** Real windows fluctuate together by 1-2% of their brightness within 0.8 s (mostly at 2-10 Hz) beyond the photon noise, in all 7 recordings, GFP included, so it is not only activity. Left and right halves of a field are hardly correlated (-0.09 to 0.48), and the measured lateral motion explains under 10% of it. Virtual trials have none.
- **Why.** `--fast_global_sd 0.06 --fast_field_sd 0.04` were set in S9's training, but only the old simulator reads them. `SceneConfig` has drifts of 0.5-8 s and no fast part, and the training passes no other scene.
- **It can be repaired** (`--virtual_fast`, slap2-F0-network#107; the default since 2026-12-27, before the `nosim` and `simfix` runs were evaluated; `--no-virtual_fast` gives the trials of S8 and S9): a global change with an SD up to 3% and three fields up to 5% (15-100 px), time constants 0.02-0.25 s. On the same 14 trial-paths the median ratio of the window's fluctuation, real over virtual, falls from 2.9 to 0.9 on GFP and from 1.9 to 1.3 on sensors; the classifier's area from 0.76 to 0.65 on GFP and from 0.65 to 0.46 at the sensors' quiet labeled pixels (all labeled ones: 0.62 to 0.60).
- **It may explain why the emphasis failed.** The large blocks of `--pooled_loss` count only on virtual trials. There the right answer for a shared change within a frame is "photon noise, do not follow it", which on real GFP is wrong; `fast` has the larger shared error there. Not tested.
- **Activity:** the 99th percentile of `fast_rel` agrees within a factor of about 2 in 4 of the 5 sensor recordings; in 780125 the virtual events are too strong (2.2 against 0.5).
- **Through the training** the errors on real and on virtual windows do not move together: in stage 2 of `fast0` real windows improve (-1.70 to -2.86%) while virtual ones get worse (-19.1 to -10.5%).

Whether the virtual trials help or harm on real recordings takes a training run without them, and one with the repaired scene. Both were started on 2026-12-27 (`nosim`, `simfix`) with `fast0`'s network, all features and recipe otherwise. Their results are in the last section.

**What can go.** `fast0` with inputs or parts removed and no retraining: trial 5 of the two held-out GFP recordings (4 trial-paths) and their injected copies. Network time (the whole network: 5.1 s): 889332_2026-12-23, one path, 25,607 pixels with data, 600 frames, 4060 Ti.

| removed | time saved (s of 5.1) | F0 change (%, RMS) | 8-frame error (% of the mean image's) | error the field shares (%) | after motion steps (%) | injected mean taken up (g890 / g895) |
|---|---|---|---|---|---|---|
| nothing (`fast0`) | - | 0.00 | 99.68 | 1.28 | 1.26 | +0.20 / -0.02 |
| `s8_ft`, for comparison (9.1 s) | - | 1.39 | 99.85 | 1.34 | 1.34 | +0.25 / -0.02 |
| slow statistics map (`slow_rel`) set to its median | 0 | 1.17 | 99.84 | 1.37 | 1.35 | +0.45 / +0.24 |
| fast maps (`fast_rel`, `fast_skew_rel`) set to their medians | 0 | 0.53 | 99.70 | 1.26 | 1.24 | +0.54 / +0.41 |
| shared-mode (SVD) maps set to their medians | 0 | 0.19 | 99.69 | 1.31 | 1.29 | +0.22 / -0.01 |
| sample counts set to their medians | 0 | 0.08 | 99.68 | 1.28 | 1.26 | +0.21 / -0.02 |
| all of these maps | 0 | 1.29 | 99.87 | 1.37 | 1.35 | +0.74 / +0.62 |
| pooled same-frame surround | 0.44 | 0.81 | 99.75 | 1.72 | 1.70 | +0.20 / -0.03 |
| its part from quiet pixels only | (in the above) | 0.15 | 99.69 | 1.35 | 1.33 | +0.20 / -0.02 |
| half-plane branches | 1.17 | 0.42 | 99.69 | 1.40 | 1.38 | +0.22 / -0.01 |
| past branch | 1.12 | 1.06 | 99.79 | 1.34 | 1.32 | +0.29 / +0.10 |
| future branch | 1.13 | 1.18 | 99.79 | 1.33 | 1.33 | +0.37 / +0.16 |
| window statistics | 0.04 | 1.36 | 99.75 | 1.26 | 1.25 | +0.44 / +0.23 |
| sub-pixel position | < 0.1 | 0.05 | 99.68 | 1.28 | 1.26 | +0.20 / -0.02 |
| half-planes, SVD maps, counts and sub-pixel position together | 1.2 | 0.47 | 99.71 | 1.42 | 1.39 | +0.23 / +0.01 |

- **The slow and fast statistics maps are needed** (partly corrected on 2026-12-28, see "Are the inputs in a form that the network can use?"). Without `slow_rel` half of the gain over the mean image is gone (0.32 to 0.16 points); without either, F0 takes up more of the injected activity (+0.25 to +0.43 points).
- **This network makes next to no use of the SVD maps, the counts and the sub-pixel position.** They cost nothing (the statistics encoder takes 0.002 s; in the registration the SVD takes under 1 s of the 29 s of the statistics alone; 780125, one trial-path, 4060 Ti; half of it is reading raw samples and frames), so they stay; the next section asks why. The test says little about the counts: setting a map to its median keeps the trial's level, and the trials here are alike in length and rate.
- **The cost of the statistics is in the registration**: 28.7 -> 44.5 s per trial-path (801381, 4060 Ti).
- **The past and future branches and the window statistics** hold the bias and the uptake of activity; they stay.
- **The pooled surround is the part that carries what the field shares**, at 9% of the network's time. The half-planes take 23% and lower the shared error by a tenth; they are the next part to try to train without.

### Why the network may not use the shared modes and the sub-pixel position (2026-12-27)

The user: the features cost nothing and could help; maybe the network is not built so that they can.

Both would act through a product that is not an input. The network can form each one, but only indirectly, and the ablation shows that it hardly does. That the missing products are the reason is a possible explanation, not tested.

- **SVD maps.** The network gets each pixel's weights on three shared modes, not what the modes do in time. The useful quantity is weight x value in the frame. In `fast0` the pooled surrounds cannot use these maps (their weights are uniform or from the fast statistics; `pool_weights` is 0). The half-plane branches can: they multiply every frame by functions of the maps (`hp_mod_in`) and sum with signed weights, but over a surround of at most 27 px, not the field, and these are the branches that contribute little. The maps then modulate the fusion, which gives the product. The signs of the weights are arbitrary from trial to trial, so this has to be learned for both.
- **Sub-pixel position.** The network gets how much interpolation blurs a frame, the same number for every pixel. What the blur does to a pixel's mean is that number times the curvature of the mean image there. The statistics encoder reads the (log) mean image with 3 x 3 layers and could compute the curvature, and its modulation of the fusion could multiply the two.
- **Counts** say how well the slow and fast maps are known. Only the statistics encoder reads them, which is where they are needed; whether it uses them would show between recordings of different length (not tested).

What the products could add, on the 4 trial-paths of the held-out GFP recordings above: the part of what `fast0` leaves (movie - F0, 8-frame means, photon-weighted) that a linear prediction from other pixels of the same frame, outside the 9 x 9 box, explains. Coefficients fitted on half of the trial and scored on the other. For scale: `fast0` gains 0.32% over the mean image.

| predictor | g890 / 1 | g890 / 2 | g895 / 1 | g895 / 2 | mean |
|---|---|---|---|---|---|
| one brightness factor for the field | 0.02 | -0.01 | 0.05 | 0.00 | 0.02 |
| brightness, shift and focus (templates: mean image, its gradients and curvature) | 0.06 | 0.05 | 0.08 | 0.03 | 0.05 |
| brightness and 3 shared modes, weights from the other half of the trial | 0.09 | 0.02 | 0.05 | 0.02 | 0.05 |
| interpolation blur x curvature (known, nothing fitted per frame) | 0.02 | 0.01 | 0.03 | 0.01 | 0.02 |
| all of them | 0.13 | 0.08 | 0.10 | 0.05 | 0.09 |
| 3 shared modes, weights from the same trial | 3.9 | 3.6 | 3.6 | 3.8 | 3.7 |

- **There is something to gain:** about a quarter of what the network gains now, in changes that neighbours share.
- **The last row is a trap, not a gain.** Weights from the whole trial hold the pixel's own photon noise. With the modes' values as an input they would let the network predict that noise, across the blind spot. Weights for a frame have to come from other parts of the trial.
- **On sensor recordings** a shared mode can be synchronous activity, which F0 must not follow. Shift, focus and blur follow the mean image and are safer. Not tested here.
- `--motion_features` (shift and blur fitted per pixel's surround) did not help v10b in November, on another network and with simulated motion that did not match.

**Next design to try:** the products as inputs of the fusion: the shift, focus and blur templates fitted over the field without the pixel's box, and the modes' values with weights from other parts of the trial.

### Are the inputs in a form that the network can use? The modes' time courses, Z motion, and the statistics maps (2026-12-28)

The user: the shared modes may not help because their time courses are not given; is the other information fed in optimally? Then: are the simulations made from 3D reference stacks, and how much Z motion do they have?

Released network `iGluSnFR4f_80Hz_v1`, no retraining. Test: how much of what it leaves (movie - F0, 8-frame means, photon-weighted) a linear prediction explains, always from pixels outside the pixel's 9 x 9 box, with coefficients fitted on half of the trial and scored on the other. Trial 5 of the two held-out GFP recordings; 288 bins of 8 frames, 8,400 to 11,500 pixels per trial-path. Scripts and logs: `D:/GIAnT_testdata/s9/inputs` (`sig*.py`, `maps9.py`, `noisefit.py`, `stackz.py`).

**The time courses are the missing piece, and the weights need several trials.** `v1`: what the network gains over the mean image. The rows below it: what is explained on top of `v1`.

| % of the 8-frame energy | g890 / 1 | g890 / 2 | g895 / 1 | g895 / 2 | mean |
|---|---|---|---|---|---|
| `v1` over the mean image | 0.40 | 0.21 | 0.95 | 0.23 | 0.45 |
| + 3 modes x time courses, weights from one other trial | 0.19 | 0.06 | 0.14 | 0.01 | 0.10 |
| + weights from 4 other trials | 0.42 | 0.25 | 0.49 | 0.05 | 0.30 |
| + weights from 9 other trials | 0.44 | 0.24 | 0.53 | 0.05 | 0.31 |
| + 8 modes instead of 3 | 0.45 | 0.25 | 0.52 | 0.04 | 0.32 |
| + 3 modes (9 trials), shift, focus and blur | 0.52 | 0.31 | 0.56 | 0.06 | 0.36 |
| 3 modes (9 trials) on the mean image, without the network | 0.67 | 0.40 | 1.46 | 0.16 | 0.67 |

- Three modes and their time courses, used linearly, explain more than the whole network does (0.67 against 0.45%), and almost half of that (0.31) is still missing from the network's F0.
- The previous section found only 0.05%, because its weights came from half a trial (9 s). The modes saved per trial (3 weights and time courses in each `*_REGSTATS-80Hz.h5`) are enough to make a recording's modes, so nothing has to be registered again.
- More than 3 modes, or more than about 4 trials, add little. Averaging the time courses over up to 9 frames changes little.
- One pair of coefficients (brightness, modes) taken from the other mouse gives 0.29% on average instead of 0.31%: a network can learn this once.
- **False correlation between sites.** 44-66 sites of 5 x 5 px per trial-path on GFP, where nothing is active; mean squared correlation beyond chance, x 1000: 8.2 with the mean image as F0, 2.9 with `v1`, 0.5 with the time courses added (coefficients of the other mouse).

**Activity.** F0 must not follow events.

- *Independent injected events* (copies `base`, modes made from copies with events): the added part takes up -0.05 to 0.00% of the injected activity. Event by event it changes F0 by -0.23 to +0.16% of F0 for events below 25% of F0 (standard errors 0.08 to 0.45%): no effect found.
- *All sources active at once* (60 per path, added to the movies, also in the trials that give the weights): read from all pixels, the time courses take up 6 to 27% of the activity. Read only from pixels away from the active ones, 0.0%, with 0.28, 0.19, 0.39 and 0.04% still gained.
- *Sensor recording* (780125, 2 trials x 2 paths): at quiet pixels the modes explain 0.17 to 0.46% on top of `v1`, like GFP. Read from quiet pixels (`fast_skew_rel` below its median, away from the most active ones), they take up 0.1 to 0.4% of the events, 0.2 to 0.5% in the 5% most synchronous bins.

So the time courses have to be read from quiet pixels. One sensor recording only.

**The modes contain Z motion, but it is a small part of them.** Stack planes (1 um apart) were placed on the trial-mean image (correlation 0.94 to 0.99), and the image's slope along Z, without its part from brightness and in-plane shift, was compared with the modes' weights. The second and third rows go the other way (`zshare.py`): of the modes' variance that repeats between odd and even trials, the part that the slope explains.

| | 780125 / 1 | 780125 / 2 | 847983 / 1 | 847983 / 2 |
|---|---|---|---|---|
| part of the slope along Z that the 3 modes hold | 50% | 34% | 14% | 0.9% |
| the same for other places of the stack: mean (99th percentile) | 0.1 (0.6)% | 0.1 (0.9)% | 0.2 (1.0)% | 0.2 (1.2)% |
| part of the modes' variance that the slope explains | 21% | 12% | 14% | 1% |
| the same for other places of the stack: mean (99th percentile) | 0.1 (0.4)% | 0.1 (0.5)% | 0.3 (1.6)% | 0.2 (0.9)% |
| Z motion left in the registered movie, as the modes hold it: SD / largest range in a trial (um) | 0.05 / 1.3 | 0.05 / 1.2 | 0.03 / 0.25 | 0.01 / 0.08 |

- So in three of four paths Z motion is certainly in the modes, as 12 to 21% of their variance. That is a lower bound, since the slope measured in the stack is noisy. Brightness and in-plane shift explain 5 to 58%. The rest is not explained here.
- The image changes by 34 to 44% of a pixel's brightness per um (RMS; the stack's noise included), so 0.05 um is 2% of F0.
- On g890 and g895 no stack was at hand. Mode 1 has the same time course in the two paths of g890 (r = 0.60), which image different planes, and follows the microscope's Z estimate in all four trial-paths (|r| 0.26 to 0.77).
- The stack's slope along Z as the only template explains 0.06 to 0.15% on 780125 (the modes 0.18 to 0.46%) and takes up -0.02 to +0.06% of the events: it holds neither activity nor the recording's noise.

**The simulations have no Z motion and do not use stacks.** A virtual trial's tissue is the mean image of one real trial, a flat image. It moves in plane only: the recorded trial's motion, and 0.08 to 0.16 px of slow residual drift per axis. The closest thing to Z motion are the fast brightness changes (`--virtual_fast`: a global one of up to 3%, three smooth fields of up to 5%, 15 to 100 px wide, 20 to 250 ms). They are smooth, and mode 1 is not: smoothed over 15 px, 29 to 57% of its repeatable pattern is left. The GFP and the real windows are recordings and have the real Z motion. Virtual trials are half of stage 1 and a quarter of stage 2.

**The other inputs**

- **Pooled surround of the same frame:** used completely (0.01% left).
- **Time context:** nearly so. With pixels taken together by brightness, 0.04 to 0.13% is left on GFP: F0 follows slow changes slightly too little.
- **Shift and focus templates:** 0.01 to 0.09% (mean 0.06%). **Sub-pixel blur x curvature:** 0.01%.
- **Motion traces, online X/Y/Z, registration error, focus gain and loss,** each with a slope per pixel from 4 other trials: at most 0.08%.
- **Statistics maps: the trial's own `slow_rel` is mostly noise, and the network is rewarded for using it.** On these GFP recordings a pixel's `slow_rel` correlates at 0.02 to 0.09 with that of another trial and at 0.03 to 0.25 with the mean of nine. It is the variance of about 23 blocks, so photon noise alone gives it an SD of 0.35. A pixel whose blocks differ by chance gets a high value, and following its neighbouring frames then "explains" its noise: in pure noise, a time-context predictor by thirds of `slow_rel` explains 0.37%, and 0.00% with another trial's `slow_rel`.

| `slow_rel` given to `v1`: gain over a flat map (points) | g890 / 1 | g890 / 2 | g895 / 1 | g895 / 2 | mean |
|---|---|---|---|---|---|
| the trial's own | 0.18 | 0.12 | 0.19 | 0.08 | 0.14 |
| mean of nine other trials | 0.04 | 0.01 | 0.08 | -0.01 | 0.03 |

This corrects "The slow and fast statistics maps are needed" above: their effect on the injected activity stands, but most of what `slow_rel` gains in the error against the recording is this trial's noise. The part of it that is a real change of only this trial cannot be told apart here. Errors against the recording favour networks that use the trial's own maps; compare networks with maps of other trials, or on simulations with a known F0.

**Next network, in this order**

1. **Shared change as an input:** for each pixel and frame, weight x time course for brightness, the 3 modes, shift and focus. Weights from the other trials of the recording (never the trial itself), time courses fitted per frame on quiet pixels without the pixel's 9 x 9 box. As extra channels of the fusion that start at zero, so that training starts from `v1` exactly. Recordings of one trial get zeros and a flag.
2. **Shared modes, with their Z motion, in the virtual trials,** or half of stage 1 teaches the network that these channels are empty: the measured modes of real recordings as further images with time courses of their own (they hold the Z motion and what else is shared). A slab of the reference stack moved along Z (SD about 0.05 um with excursions of up to 1 um) is the cleaner simulation, but covers only the smaller part of the modes. Events that many sources share, so that it learns when not to follow a mode.
3. **Statistics maps of the recording without the predicted trial.** `--session_maps` pools all trials, the predicted one included.

### Without simulations, and with repaired ones (2026-12-27)

Two runs with `fast0`'s network, features and recipe: `nosim` has no virtual trials: stage 1 is GFP with injected events only, stage 2 real recordings and GFP in the same proportion as before (0.4 to 0.35). `simfix` has the repaired ones (`--virtual_fast`), at the same shares as `fast0` (half of stage 1, a quarter of stage 2). One run per recipe, so differences between seeds are not known. `nosim` took 2.8 h, `simfix` and `fast0` 4.6 h: nothing has to be rendered. The last checkpoint of stage 2 (step 1400) is compared.

**Held-out GFP** (`g890`, `g895`; 10 trials each, both paths). Shared error and motion steps: trial 5 only (4 trial-paths).

| | `s8_ft` | `fast0` | `nosim` | `simfix` |
|---|---|---|---|---|
| 8-frame error, % of the mean image's: g890 / g895 | 99.96 / 99.31 | 99.75 / 99.10 | 99.55 / 98.84 | 99.74 / 99.05 |
| bias (%, positive: F0 too low): g890 / g895 | -0.05 / -0.08 | +0.20 / +0.33 | +0.31 / +0.42 | +0.22 / +0.37 |
| injected mean taken up: g890 / g895 | +0.24 / -0.03 | +0.20 / -0.04 | +0.19 / -0.04 | +0.19 / -0.06 |
| the same, events of 2-4% of the brightness | +0.42 / +0.28 | +0.36 / +0.19 | +0.34 / +0.16 | +0.34 / +0.18 |
| error the field shares (%) / after motion steps (%) | 1.34 / 1.34 | 1.28 / 1.26 | 1.16 / 1.14 | 1.16 / 1.15 |

**Eight real sensor recordings** (96 windows each, the same for all networks; 4 mice held out of training, 4 used for validation). Error of 8-frame means against the mean image, mean over mice:

| | `s8_ft` | A2 | `fast0` | `nosim` | `simfix` |
|---|---|---|---|---|---|
| footprint support (%) | -2.94 | -4.59 | -3.96 | -2.63 | -4.47 |
| labeled pixels outside footprints (%) | -2.80 | -3.69 | -3.45 | -2.86 | -4.00 |
| background (%) | -0.65 | -0.88 | -0.83 | -1.01 | -0.83 |
| mice where it is lower than `fast0`'s: support / background | 1 / 0 | 8 / 8 | - | 4 / 8 | 7 / 4 |
| support without the 9 hardest windows (%) | -3.13 | -4.76 | -4.46 | -4.26 | -4.61 |

(Hardest windows: those where any of the networks is more than 1.5% worse than the mean image and which count for more than 0.03% of the mouse's sum.)

- **`nosim` is the best network on dim and GFP pixels and the worst of the new ones on bright sensor pixels.** In 876767 its error is lower than `fast0`'s up to 3x the median brightness, equal at 3-10x and higher above (10-30x: -6.7 against -8.1%).
- **`simfix` is `fast0` with less shared error and better bright pixels.** In typical windows the two are level (`simfix` lower in 46% of them at footprint support). The shared error falls by 9%, as without simulations, which fits the idea that the old virtual trials taught the network not to follow what neighbours share.
- **One reading:** simulations help where recordings are short of examples, above all at bright pixels, and cost some accuracy at dim ones. With one run per recipe this is not shown. A smaller share of them was not tried.

**Extremely bright objects are a weakness of every recipe.** The losses of `nosim` come from few windows: +8.4% at footprint support in 776270 (window 51 alone 7.3 points) and +5.5% at labeled pixels in 876767 (windows 64 and 75). They hold objects about 350 times as bright as the trial's median pixel, without fitted activity, where F0 is too high: in window 51 by 13% on the brightest pixels in `nosim`, 7% in `fast0`, 2% in `s8_ft`.

- **It changes from checkpoint to checkpoint in every run.** On pixels above 100x in window 51, F0 is off by between -1.4 and +32% over the steps of `fast0`, -5.7 and +5.7% in `nosim`, -5.2 and +7.5% in `simfix`. Averaging the last 8 checkpoints helps only partly, so where a run ends is partly chance, `simfix`'s good end included.
- **Why.** The movie enters as movie / scale, with the trial's median brightness as the scale, and linearly. Typical pixels are at 1-10; at 350 the network extrapolates.
- **The GFP tests cannot see it:** the held-out fields reach 16x. Up to there every network is within about 1% of the recording at every brightness.
- **A larger scale repairs it without training.** Predicted with 2 or 4 times the scale, the error above 100x goes from between -4 and +17% to between -8 and +1% (3 networks, 2 checkpoints each; 8 windows of 2 recordings, the ones it was found on). At 4 times the scale dim pixels (up to 3x) lose 0.05-0.2 points, so it should be used only around bright objects. Not built in, not tested on other recordings.
- **In training,** a random scale per window would show the network such values. Not tried. What was added instead: very bright objects in the virtual trials (next section).

**Source extraction** with `simfix`'s baselines (`giant silo`, GIAnT-Python 3640b01, as for `fast0` above; not run for `nosim`):

| | `s8_ft` | A2 | `fast0` | `simfix` |
|---|---|---|---|---|
| false sources without injections: g890 / g895 | 3 / 0 | 2 / 1 | 2 / 1 | 2 / 0 |
| false sources with injections: g890 / g895 | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 |
| injected sources found: g890 / g895 | all / all | all / all | all / all | all / all |
| size of the same injected events minus `s8_ft`'s, % of the true size, at size 0.25: g890 / g895 | - | -1.2 / -0.2 | -3.1 / -1.3 | -3.3 / -1.4 |
| the same at size 1 | - | -0.3 / -0.1 | -0.7 / -0.3 | -0.8 / -0.4 |
| the same at size 8 | - | -0.1 / -0.1 | -0.1 / -0.1 | -0.2 / -0.1 |

`simfix` and `fast0` are the same here: the same events differ by at most 0.25% of their size on average. Both are smaller than `s8_ft`'s, which is towards the truth (small events come out too large on average). Two or three false sources are too few to rank the networks.

**Simulations without activity** (the old simulator, not trained on; without statistics maps): `nosim` is far worse than the others there, +24% at background pixels against -8% for `fast0` and -9% for `simfix`. Why is not known: none of the three saw windows without maps in training. Real background pixels show the opposite order. Until it is understood, a recording without `REGSTATS` files is another reason not to use `nosim`.

**Recommendation:** `simfix` for iGluSnFR4f. In these tests it is never clearly worse than `fast0`, and better than `s8_ft` except for a slightly lower F0 on GFP (0.2-0.4% too low, against 0.1% too high). The iGluSnFR4s network trains with the repaired simulations, now the default. Before the next training: a random scale per window, for the bright objects.

### Very bright objects in the virtual trials (2026-12-28)

**What the objects are.** By their looks the neuron's cell body: a strip scanned across it shows two bright membranes and a dimmer inside. In 776270 (window 51) it reaches 376 times the trial's median pixel, in 876767 (window 64) 492 times. The GFP fields that are trained on reach 16-25 times. A few training sessions have such strips (780125: 180 times, 776266: 234 times), but few windows show them. In 776270 GIAnT fitted footprints on the whole object, in 876767 on 67 of its 577 pixels.

**Their noise is photon noise.** Fast variance over Poisson variance at 100-500 times the median: 0.96-1.03 in 876767 (about 8 photon events per sample); 2.4 in 776270, where the interpolation's variance factor is 2.0, so about 1.2. The object's pixels fluctuate together with an SD of about 2.4%.

**What was added** (`--virtual_bright SHARE`, `virtual.bright_object`): in that share of the virtual trials, an ellipse with a bright rim and a dimmer inside in the plane of the tissue, half-axis 6-30 px, peak 30-1000 times the median pixel, both log-uniform, at a pixel where the loss is computed. It goes through the same raster, motion, shared brightness changes and photon noise as the rest of the tissue.

- **Poisson at any brightness.** The number of events in a sample is a Poisson draw. In samples with 32 events or more, how many pulses have each length (1 to 4 samples) is drawn exactly, and the sum of 16 or more pulses of one length is one normal draw with their mean and covariance. Everything else is drawn pulse by pulse.
- **Activity stays as it was:** the sources sit where they would without the object, or all of them would sit on it. Those that fall inside it have events of the usual dF/F.
- **The loss** weighs squared errors by 1 / photon noise, so the same relative error costs 100 times as much at 300 times the median as at 3. In training trials with an object the weight of pixels above 30 times the median is held at that of 30 times. Validation windows have no such object: a few pixels would decide the scores, and these would not compare with earlier runs.
- **Other trials do not change:** the object has its own random draws, and a trial that gets one keeps its template, window and motion.

**Checks** (templates of 780125, 804733, 878030 and 885235; movie without events minus the noise-free baseline): variance over the expected photon noise 0.98-1.05 at every brightness from 1 to 1000 times the median (878030 has 1.02-1.05 from 5 times up, the others 0.98-1.02; 0.95 once, on 33 pixels); the mean is off by at most 0.07%. Photon events are now drawn in blocks, so the memory of a worker does not grow with the object (780125: 5.6 GB at the peak with and without one of 1000 times; 11.2 GB before that change). Rendering takes no longer with an object than without.

**Result:** it does what it was made for. On pixels above 100 times the median the spread of F0 over the checkpoints of steps 900-1400 falls from 1.61 to 0.69%, the largest excess from +3.0 to +0.9%. The other tests are in "Results of the two trainings" below.

### Shared changes as an input, statistics maps from the other trials, and measured modes in the simulations (2026-12-28)

The user: "Yes, build in the changes and train another 4f network on codeocean". The reasons are in "Are the inputs in a form that the network can use?" (2026-12-28).

**1. What the whole field does in a frame** (`--shared_change`, `sharedchange.py`, `model.shared_features`).

- **The fit.** The change of every frame from the mean image is fitted over the field with 7 images: the mean image (brightness), three modes, and the mean image's two gradients and Laplacian (shift and focus). A pixel weighs by 1 / (photon noise + 5% of its brightness, squared).
- **Quiet pixels only:** those whose fast changes are not skewed, in this trial and in the others, and that are not near an active one. This was meant to keep synchronous activity out of F0. It does not: at synchronous moments of three held-out recordings, F0 rose by 6.6% at the sources, where the signal rose by 10.9% (2026-12-30, 51 moments, one trial each; `iGluSnFR4f_80Hz_v1`: 3.0%). With the modes' part of the input switched off, and nothing else changed, it rose by 2.0%; without the brightness part by 6.7%, without shift and focus by 6.3%.
- **Blind.** The pixel's own box (9 x 9) is taken out of the sums before they are solved, exactly in the data and to first order in the matrix.
- **What the network gets:** for the frame and for the 8 frames around it, the change of the pixel from brightness, from the modes and from shift and focus, as fractions of its mean; the noise of the three; how many trials the modes come from. These 11 numbers enter the fusion. The six changes also enter the log correction through gates that the network can vary; they start at the values that fitted best on GFP (brightness 0.15, modes 0.3, shift and focus 0.45 for one frame; 0.1, 0.3, 0 for eight).

**2. Maps from the recording's other trials** (`--others_maps`, `othertrials.py`). Slow variance and shared modes of a trial hold the noise of the frames that are predicted. They now come from the other trials.

- **How modes are combined.** Each statistics file holds three modes of its trial, in any order, sign and mixture. They are not matched to each other. All modes of the other trials (27 images for 10 trials) are aligned by the mean images and stacked, in units of photon noise, and the three leading modes of the stack over quiet pixels are taken. That result does not depend on how each trial's modes are ordered or mixed.
- The trial's fast maps, counts and photon noise stay its own: they show where this trial is active.
- `--others_drop 0.1`: a tenth of the training windows have no other trials.

**3. The recording's own modes in the simulations** (`--virtual_modes`). In that share of the virtual trials the modes of all trials of the recording, with the time courses of one of them and a faster part, replace the smooth random fields. So the simulations hold its motion through focus as far as the modes show it (12 to 21% of their variance on three of four GFP trial-paths). The drift and the residual motion are halved there. Virtual trials get "other trials" too: the leading modes of their own shared changes with the noise of 1 to 12 trials. An injected trial's other trials have the slow variance of its events without their noise, over the injected mean's photon noise; the change of the trial's own map would bring its noise back.

**Checks**

*The network's own code on held-out GFP*, features and gates on top of `iGluSnFR4f_80Hz_v1`, gates fitted on one half and scored on the other. Error reduction in percent, 8-frame means / single frames:

| | g890 / 1 | g890 / 2 | g895 / 1 | g895 / 2 | 780125 trial 3 / 1 | 780125 trial 5 / 2 |
|---|---|---|---|---|---|---|
| fitted gates | 0.59 / 0.26 | 0.36 / 0.18 | 0.57 / 0.26 | 0.11 / 0.06 | 0.31 / 0.19 | 0.76 / 0.33 |
| six pooled modes instead of three | 0.60 | 0.34 | 0.55 | 0.10 | 0.33 | 0.82 |

- For scale: `iGluSnFR4f_80Hz_v1` gains 0.45% over the mean image on the first four.
- Six modes are not better, so three are used.

*Size of the shared changes*, the fit's sums over quiet pixels in units of one frame's photon noise (squared), geometric mean of 8 trial-paths of 4 sensor recordings (two draws each); two GFP trial-paths of 847983 agree:

| | recorded | modes | modes, half the drift and motion | the same, modes x 0.4-1.2 |
|---|---|---|---|---|
| faster than 0.8 s | 39 | 33 | 33 | 25 |
| slower | 32 | 51 | 39 | 26 |
| brightness alone, fast | 12.8 | 6.6 | 6.3 | 4.6 |
| brightness alone, slow | 9.9 | 13.7 | 11.1 | 7.9 |

The third column is the default. Fast changes of the brightness alone are half as large as in recordings; part of that is likely activity that quiet pixels still show.

*Loaders* (one worker, two trials each; peak memory and the time to render a trial, without and with the new fields): injected 2.8 and 2.9 GB, 81 and 82 s; virtual 3.7 GB both, 62 and 71 s. Real windows take 2 to 6 s instead of 2 to 3 (the field's frames are read once more).

*Code:* with changed values in a pixel's box, and the field's sums made from the changed movie, its features stay the same (float32: 2e-4). A checkpoint without the inputs gives the same baselines when nothing is known of the field. The `--sparse` stream engine gives `predict_trial`'s baselines. The dense stream engine does not take the inputs.

**Results:** next section.

### Results of the two trainings (2026-12-28)

`bright`: the recipe of `iGluSnFR4f_80Hz_v1` with `--virtual_bright 0.25`. `shared`: the three changes above on top, started from `bright`'s last checkpoint. Both ran 1800 + 1400 steps; one run per recipe.

| | `iGluSnFR4f_80Hz_v1` | `bright` | `shared` |
|---|---|---|---|
| held-out GFP 890919 / 895958, 8-frame error, % of the mean image's | 99.74 / 99.05 | 99.76 / 99.06 | **99.27 / 98.21** |
| the same, F0 too low by (%) | 0.22 / 0.37 | 0.24 / 0.38 | 0.08 / 0.22 |
| the same, mean squared z | 1.000 / 0.974 | 0.998 / 0.972 | 0.984 / 0.959 |
| false sources on the two plain GFP recordings | 2 | 3 | 0 |
| false sources / share found with injected sources | 2 / all | 2 / all | 0 / all |
| share of the injected activity that F0 takes up (leak), standard set, 890919 / 895958 | 0.19 / -0.06 | 0.21 / -0.01 | **0.12** / -0.07 |
| the same, small and frequent events | 0.93 / 0.91 | 0.93 / 0.90 | 0.93 / 0.90 |
| 8 sensor mice, real windows, footprints: against v1 (points) | | +0.42 (+0.21 to +0.56) | -0.17 (-0.44 to +0.19) |
| the same, background | | +0.02 (+0.01 to +0.02) | -0.04 (-0.08 to -0.01) |
| 5 training recordings, footprints: against v1 | | +0.33 (+0.15 to +0.49) | +0.40 (+0.18 to +0.62) |
| the same, background | | | +0.10 (+0.07 to +0.13) |
| pixels > 100x the median: spread over checkpoints (%) | 1.61 | 0.69 | 0.34 |
| prediction of the held-out sets, run time (min) | 28.1 | 29.3 | 30.2 |

- **`shared` is the best network on held-out GFP**, where nothing is active and the recording itself is the test: against the mean image it gains 0.7 and 1.8%, v1 0.3 and 1.0%.
- **Small injected events keep their size.** The median change per event is at most 0.3% in every size class. The mean change of the smallest class in 890919 is larger (-5.7% of the true size, 95% -8.9 to -2.8, at a fitted size of 5.3 times the true one); 8 of 60 sources make it, and their traces have up to 12% less noise. The fitted traces follow the true events better at 55 of 60 sources (890919) and at 85 of 120 (895958), by small amounts (median correlation +0.002 and +0.001).
- **On footprints of sensor recordings it is level with v1:** better in 3 of 8 mice (by 0.4 to 2.0 points), worse in 5 (by 0.2 to 0.5).
- **The new input itself** (`shared` with it switched off, 5 training recordings): -0.21 points at footprints (-0.46 to +0.06), -0.06 in the background (-0.08 to -0.05). Switching it off is not the same as training without it.
- **Tests on real windows favour v1 a little.** v1 reads slow variance and modes of the trial it predicts, which hold the noise of the predicted frames; `shared` takes them from the other trials. Without any maps and shared changes (same windows of the 5 recordings) v1 loses 0.22 points in the background and `shared` 0.08, and `shared` is then the better one there (-0.05, -0.06 to -0.03). At footprints it stays 0.4 behind on these five.

**Open: the activity-free simulations.** On the older template simulator's recordings without activity (`free`), the background error against the mean image is -9% for v1 and `bright` and **+6% for `shared`** (worse in 8 of 8 mice; dim: +2, +2 and +20%).

- *It does not happen on real background.* The same loss there would be +0.21 to +0.30 points in every mouse; measured are -0.24 to +0.07, -0.04 on average.
- *Missing inputs are not the cause.* These windows have no statistics maps and no shared changes, but without them `shared` is not worse than v1 on real background (above).
- *What fits, not tested:* networks score by how much their training simulations resemble these (smooth, slow, local fluctuations). `s8_ft` trained on this simulator: -27%. Virtual trials with such smooth fields: -8 to -9%. `shared`, where measured modes replace the smooth fields in two thirds of the virtual trials: +6%. `nosim`, without simulations: +24%.

**Correction.** The first report on `bright` gave 7 points less error on labeled tissue in the 8 sensor mice. That number is from the activity-free simulations made from those recordings. On their real windows `bright` is 0.4 points worse than v1 at footprints. `cmp_sensor.py`'s kinds `free` and `freedim` are simulations. It also called `bright`'s F0 slightly higher; the bias is truth minus F0, so in those simulations it is lower (1.2 instead of 1.1% too low on labeled pixels, 0.9 instead of 0.5% in the background).

**Recommendation:** `shared` for iGluSnFR4f, and its recipe for the iGluSnFR4s network. It needs the statistics files of the recording's other trials when it predicts, and the `--sparse` engine.

**Adopted (2026-12-29, the user: "adopt it as v2"):** released as `iGluSnFR4f_80Hz_v2`, the current network. `giant silo --f0-ckpt` runs it without a change to GIAnT-Python: its `predict-registered --fast` command takes the `--sparse` engine by itself and finds the other trials' statistics files beside the registered movies (checked on trial 4, both paths, of a five-trial copy of the GFP recording 847983: all four other trials read, 8-frame error 99.56 and 99.44% of the mean image's, v1 99.63 and 99.73%).

### The iGluSnFR4s network (2026-12-30)

`iGluSnFR4s_80Hz_v1` (run `igs4s`) is the network and recipe of `iGluSnFR4f_80Hz_v2` for iGluSnFR4s, whose events decay with about 153 ms.

**No iGluSnFR4f data** (the user, 2026-12-29): "No iGluSnFR4f data (or mice with ambiguous metadata about the iglusnfr variant) should be used to train the 4s network". So it starts from random weights and is trained on:

- **Real windows and simulation templates:** three iGluSnFR4s recordings of two mice (832049_2025-12-06, 837963_2026-05-09 and 2026-09-22; 278 trials), half of the real windows from each mouse.
- **Exact targets:** the three GFP fields (847983, 890919_12-15, 895958_12-16) with 153 ms events from the loader (`--gfpinj_tau_s 0.153 --gfpinj_keep 0.825`).
- **Simulated trials** at 1 to 30 times their recording's event rates (`--virtual_rate_factor 1,30`), since iGluSnFR4s recordings have few events: 0.2 to 7 detected per second and field, against 7 to 110 with iGluSnFR4f.

Settings of the indicator: `--gap 46 --event_margin 46`, `--mask_widen_tau 3` (the exports' activity masks are 2 decay constants wide). Stage 1 took 5500 steps, Stage 2 1800; 6.5 h on an L40S. Two things still come from iGluSnFR4f work: the RCaMP3 unmixing matrix, and settings such as network size and loss weights.

**Tests.** Held-out GFP 890919_12-16 / 895958_12-15, both with stored 153 ms events in two further versions, and the held-out mouse 837962. One run per network.

| | `iGluSnFR4f_80Hz_v2` | `iGluSnFR4s_80Hz_v1` |
|---|---|---|
| GFP without events: F0 too low by (%) | 0.06 / 0.21 | 0.27 / 0.56 |
| the same, mean squared z | 0.977 / 0.959 | 1.003 / 0.980 |
| the same, 8-frame error, % of the mean image's | 99.32 / 98.59 | 99.34 / 98.66 |
| `base` (events of all sizes, 0.59 a second and source): share of an event's time course in F0 (%) | 1.9 / 1.5 | 0.13 / 0.07 |
| the same, F0's level at the sources (%) | +2.9 / +4.3 | -1.8 / -3.4 |
| `small_busy` (sizes 0.25 to 1, 1.0 a second): F0's level at the sources (%) | +3.8 / +5.7 | +3.5 / +5.0 |
| 837962, F0's rise 0 to 0.1 s after isolated events, two paths (% of F0; the median event is about 300%) | 7.4 / 6.6 | 3.0 / 3.1 |
| 837962, quiet samples: F0 below the signal at source pixels (%) | 1.0 | 3.2 |

- **The baseline does not follow injected events.** Around an isolated one it stays within 0.2% from 0.2 s before to 0.77 s after the peak. **At real events of the held-out mouse it still rises by 3%,** which is not explained; activity shared by neighbouring pixels is one possible cause.
- **Its level at the injected sources of the held-out GFP recordings is off by 2 to 5%,** more than the 0.5% that was aimed for, and less than `iGluSnFR4f_80Hz_v2`'s on the same recordings.
- **At the sources found on 837962 it is about 4% higher than at equally bright places without sources** (2026-12-30; median of 264 source-trials of trials 10 and 30; by quarter of the SNR 1.9 / 2.8 / 4.6 / 7.1%). The true baseline there is not known, so this is a difference between places, not a measured error; that it grows with the SNR suggests activity in F0. At 1 of 143 sources it also jumps during long bursts: more than twice its lowest level for 26% of the time. `iGluSnFR4f_80Hz_v2` has such a source there too (1 of 131). A burst that outlasts the blind window probably reads as a brighter baseline; not tested.

**Source extraction** with GIAnT-Python on the six GFP sets (two paths each), with the settings of a network baseline; the median baseline has its own settings:

| | `iGluSnFR4f_80Hz_v2` | `iGluSnFR4s_80Hz_v1` | moving median |
|---|---|---|---|
| false sources in all | 0 | 3 (one bright spot) | 187 |
| injected sources found, `base` (%) | 97 to 100 | 97 to 100 | 97 to 100 |
| events of size 0.25 / 0.5 / 1 found, `base` (%) | within 1 point of `iGluSnFR4s_80Hz_v1` | 18-31 / 38-64 / 75-92 | 5-7 / 15-27 / 49-74 |
| injected sources found, `small_busy`, four paths (%) | 0, 22, 60, 50 | 0, 35, 58, 53 | 70, 93, 97, 93 |
| false events a source and minute | 63 to 65 | 74 to 77 | 16 to 24 |

- **Events are 2 to 4% of their true size larger** than with `iGluSnFR4f_80Hz_v2`, about what that network's baseline takes away. All three arms measure events 8 to 12% too large, so this test does not show which one is nearer to the truth.
- **Sources with only small events are missed with either network.** GIAnT-Python's search for source positions loses them, not the baseline: it keeps a localized event from 6 SDs of the filtered movie on, a cut set on iGluSnFR4f. The filter for the slower decay averages more photons, so noise reaches 6 SDs about ten times less often than with iGluSnFR4f's filter, and the cut is stricter than it needs to be: most small events stay below it (median strength at size 1: 3.7 and 4.9 SDs on the two paths of one field).

**Adopted (2026-12-30, the user: "adopt and release"):** released as `iGluSnFR4s_80Hz_v1`, for iGluSnFR4s recordings only. `iGluSnFR4f_80Hz_v2` stays the default name of `slap2-f0 checkpoint`. The release file ran through `giant silo`'s prediction step, which records the indicator in the baseline files and warns for a recording of another one.

### Depth in place of the modes (2026-12-30)

Why: `iGluSnFR4f_80Hz_v2` takes part of synchronous activity into F0, because the three modes that it gets from the other trials hold activity (Kort's recordings; "Shared changes as an input"). The modes stand mostly for change of depth. The reference stack shows how a pixel changes with depth and cannot hold the recording's activity.

**The input** (`--shared_images depth`, `depthimage.py`, `sharedchange.SharedField(kind="depth")`). In the fit of each frame over the quiet pixels one image, a pixel's change per micrometre of depth, takes the place of the three modes. The depth of a frame is what this fit finds; no depth trace is read.

- **The image** is the stack's (`code/run --mode depth_images`, from the trial tables), corrected by the recording's other trials: the part of their stored modes that looks like the stack's image is a change of depth, and every pixel's regression on it follows from the stored weights. The result is drawn to the stack's image by the photon noise.
- **Brightness only slowly.** The network gets the field's brightness averaged over 0.5 and 2 s (Gaussian SD), no longer the frame's. On GFP the field's brightness changes by 0.4 to 0.5% per octave between 0.3 and 10 s, alike in both imaging paths (the laser). What quiet pixels share faster than that is activity in sensor recordings. Training windows of real recordings hold only their own frames, so the loader makes this course once from all of the trial's frames, as prediction does, and keeps it (`WindowDataset._slow`). The first `depth` training (f0s9_depth) still took it from the statistics file's three modes: over 17 trials of five recordings the 2 s course correlates with the frames' at 0.8 to 1.0 in 13, at 0.67 in one and not at all in three.
- A recording without a stack gets no depth change. Brightness, shift and focus stay. The same holds where a run does not find the images: `code/run` looks for them in every data asset mounted as `*depth_images*`, and a prediction says when a trial has none.

*On held-out GFP* (890919, 895958; 8-frame means) the fit with this image explains 2.06% of the variance against 2.40% with v2's modes; of single frames 1.23% against 1.21%. *At synchronous moments* of two held-out sensor recordings, percent of the level at the sources:

| | activity | v2's modes read | the depth image reads | the frame's brightness reads |
|---|---|---|---|---|
| 810196 | 12 | 9.1 | 0.13 | 4.6 |
| 829704 | 3.8 | 2.5 | 1.1 (it really moved) | 0.9 |

### Synchronous activity in the training (2026-12-30)

When many sources are active at once, the tissue between them brightens as well: 3 to 5 px from a source by 20 to 28% as much as the source, at 5 to 8 px by 5 to 11%, at 8 to 12 px by 2 to 6%, and far from all sources by 2 to 5% of its brightness (810196 and 829704). Single sources reach about 10 px. This is activity (spillover, dim synapses, light from out of focus), but in all trainings so far the simulated events ended at the sources, so any brightening between them was baseline. Changes:

- **`--diffuse`** (virtual and injected trials): brightening around every source and over the field, in proportion to the sources' activity (`virtual.DiffuseConfig`, drawn per trial, from none to somewhat above what was measured). It is a share of the light that each sample shows of the tissue, so it costs little however many sources there are (an injected trial with 150 sources: 14 of 81 s). It belongs to the activity, not to the truth of F0.
- **`--sync_upstates`**: half of the synchronous virtual trials have up-states (0.1 to 0.5 s long, 5 to 25 events per second in each source that joins), as in slow-wave sleep; in the others the shared onsets spread over 3 to 50 ms. Injected GFP trials have the designs `bursts` and `upstates` for this.
- **`--virtual_brightness`**: activity-free changes of brightness, so that not every shared change is activity: the laser's power (up to 1%, 0.3 to 10 s), blood (steps of 2 to 20% over 1 to 10 s, blotchy) and the laser's line through its lens (a band of rows, up to 20%).
- **`--virtual_depth`**: that share of the virtual trials changes with depth as their recording does, with the courses of its trials. In half of the synchronous ones the tissue also moves at the shared onsets: movement and activity often come together.
- **`--mask_synchrony`** (real windows): no loss on the whole field in frames in which many sources are active at once (`TrialFile.synchronous`). There the target of the pixels between sources holds their activity.

### Slow brightness changes: blood and laser (2026-12-30)

Do real recordings have activity-free brightness changes that F0 must follow, and how fast are they? Read from raw samples and registered movies.

- **Long dimming** (Kort's `WISC_TEST_REC_3`, 108 min, 1-s images, both imaging paths). Four times (at 20, 45, 65 and 92 min) the image dims for 2 to 3 min and recovers within 3 to 19 s, in both paths together. Green falls by 19 to 23% in the largest region of path 1 and by 11 to 15% in that of path 2. Red falls less: 9 to 12% in path 1. The red light of lipofuscin, which has no activity, falls by 5 to 11% like the other red light, so this is a loss of light and not less calcium. In path 2 the image stays at its place in the reference stack (depth within 0.1 um, sideways within 0.3 px). More blood in front of the tissue fits all of this: it absorbs green several times more strongly than red. (Path 1 cannot be placed in depth so surely: from 45 min on its best place jumps between 77.5 and 81 um.)
- **Lasting steps** (`WISC_TEST_REC_2`): four in path 2, green up by 4 to 7.5% within about 10 s and staying, red up by 1 to 3%, lipofuscin's red light unchanged. This fits less blood too, but the steps are small and a change of tonic glutamate is not excluded.
- **Laser** (889332_2026-12-17, awake): 1.4% within and 1.5 to 1.7% between trials, alike in green and red (r 0.80 to 0.95) and in both paths (0.75 to 0.96). On GFP 0.4 to 0.5% per octave between 0.3 and 10 s, shared by both paths.
- **Rows:** `WISC_TEST_REC_2` has changes along the DMD's rows of 2 to 3.5%, in part shifts of the image, and in path 2 a slow change between top and bottom with a step at about 30 min.

All of these last seconds or longer, so the network's slow brightness (0.5 and 2 s) can follow them, while up-states and evoked responses are over in 0.1 to 1 s. `--virtual_brightness` covers their sizes (blood steps of 2 to 20% over 1 to 10 s).

### Test sets with known truth, and slow waves (2026-12-30)

**GFP with everything known** (890919 and 895958, two trials and both paths each; `none`, `depth`, `bright` and the same with synchronous events, `sync`, `sync_depth`, `sync_bright`). The events are bursts or up-states with a diffuse part; the depth changes follow the recording's stack, the brightness changes are laser, blood and rows. Percent of the level, except where stated; before the `depth` network:

| | bursts, v1 | bursts, v2 | up-states, v1 | up-states, v2 |
|---|---|---|---|---|
| activity at the sources in the busiest frames | 9.6 | 9.6 | 10.3 | 10.3 |
| F0's rise there against quiet frames | 1.29 | 1.92 | 1.40 | 1.89 |
| the same with brightness changes added | 1.46 | 2.24 | 1.58 | 2.17 |
| share of the diffuse activity between sources that F0 takes up | 51 | 73 | 60 | 81 |
| size of events (1: true) | 0.95 | 0.92 | 0.95 | 0.94 |
| depth changes that F0 follows, % | 34 | 78 | 45 | 82 |
| brightness changes that F0 follows, % | 107 | 89 | 105 | 86 |

v1 takes up less activity than v2, but hardly follows changes with depth.

**Slow waves** (`WISC_TEST_REC_2`, glutamate, 12 trials, both paths). Active pixels are the half brighter in the mean image whose fast changes are the most skewed; busy frames are the 5% with the most activity over a floor of 3 s:

| | path 1, v1 | path 1, v2 | path 2, v1 | path 2, v2 |
|---|---|---|---|---|
| signal at active pixels, busy against calm frames, % | 35.8 | 35.8 | 24.4 | 24.4 |
| F0 there, % | 7.7 | 18.6 | 5.2 | 11.7 |
| share of the 0.4 to 3 Hz signal at active pixels that F0 follows, % | 26 | 59 | 25 | 55 |
| the same at quiet pixels, % | 36 | 81 | 34 | 72 |

This is what Kort reported: with v2, more than half of the slow waves is taken for baseline. Part of the signal at quiet pixels may be a real change of brightness, so the share is an upper bound of the error there. `WISC_TEST_REC_3` says the same (21 trials, 62.5 to 69.5 min): 33 and 30% with v1, 62 and 53% with v2.

**The end of a long dimming** (`WISC_TEST_REC_3`, the same trials; quiet pixels, 1-s means): in the dimming the signal is 25 and 16% below the level after it, and F0 of both networks lies within 0.7% of the signal in it and after it. Within the three trials in which the brightness comes back, F0 follows 42 to 77% (path 1) and 16 to 58% (path 2) of the 1-s changes with v1, 83 to 90% and 49 to 75% with v2.


### Results of the depth network (2026-12-31)

`depth` (assets f0s9_depth_s1, f0s9_depth_s2; the last checkpoint, stage 2 step 1346 of 1400) against `iGluSnFR4f_80Hz_v1` and `_v2`. Trained on code 8fcba83, that is with the two differences between training and prediction that were repaired afterwards (the slow brightness of real windows; windows whose depth image is hidden).

**Synchronous activity.** Test sets with known truth, mean over two GFP recordings, bursts / up-states:

| | v1 | v2 | depth |
|---|---|---|---|
| F0's rise at the sources in the busiest frames, % of the level | 1.29 / 1.40 | 1.92 / 1.89 | 0.73 / 0.75 |
| the same with brightness changes added | 1.46 / 1.58 | 2.24 / 2.17 | 0.77 / 0.82 |
| share of the diffuse activity that F0 takes up, % | 51 / 60 | 73 / 81 | 30 / 36 |
| size of events (1: true) | 0.95 / 0.95 | 0.92 / 0.94 | 0.97 / 0.98 |
| size of small events | 0.78 / 0.73 | 0.75 / 0.71 | 0.82 / 0.77 |
| depth changes that F0 follows, % | 34 / 45 | 78 / 82 | 85 / 89 |
| brightness changes that F0 follows, % | 107 / 105 | 89 / 86 | 89 / 87 |
| truth minus F0, % | 0.36 / 0.57 | 0.25 / 0.37 | 1.22 / 1.43 |

Kort's slow waves, path 1 / path 2, share of the 0.4 to 3 Hz signal at active pixels that F0 follows, %:

| | v1 | v2 | depth | depth, image hidden |
|---|---|---|---|---|
| `WISC_TEST_REC_2` | 26 / 25 | 59 / 55 | 15 / 16 | 15 / 16 |
| `WISC_TEST_REC_3` | 33 / 30 | 62 / 53 | 31 / 26 | 23 / 19 |

In `WISC_TEST_REC_3` 6 to 9 points come through the depth image, whether real movement or activity is not known. At the end of its long dimming the signal over F0 differs by less than 0.2% between inside and after it, as with v1 and v2.

Synchronous moments of three held-out sensor recordings (51 bursts; the signal rises by 10.9% at the sources, 4.9% at equally bright places): F0 rises by 3.0 / 2.6% with v1, 6.6 / 4.1% with v2, 2.5 / 2.0% with depth.

**Everything else.**

| | v1 | v2 | depth |
|---|---|---|---|
| held-out GFP, 8-frame error, % of the mean image's (890919 / 895958) | 99.74 / 99.05 | 99.27 / 98.21 | 99.43 / 98.60 |
| the same, truth minus F0, % | 0.22 / 0.37 | 0.08 / 0.22 | 1.10 / 1.23 |
| false sources on the two (as recorded / with injected sources) | 2 / 2 | 0 / 0 | 0 / 0 |
| injected sources found, of 240 | 240 | 240 | 240 |
| dim and small sources found (847983_dim, of 219; trials 1 to 3 were training data of all three) | 142 | 140 | 143 |
| false sources there | 0 | 0 | 0 |
| sensor recordings, eight mice, error around sources against v2, points | +0.17 [-0.19, +0.46] | 0 | -0.54 [-0.78, -0.37] |
| activity-free simulations, the same | +8.4 [+3.9, +10.4] | 0 | +3.1 [+1.9, +4.0] |
| the same with a third of the photons | +9.8 [+5.0, +12.6] | 0 | +19.5 [+17.2, +22.3] |
| the same, truth minus F0, % | 1.95 | 1.46 | 3.32 |

The network's F0 is lower than v2's everywhere: by about 1% on GFP and in sensor recordings, by about 2% around sources in dim simulations without any activity (6 to 7% below the truth in the two worst mice). More than half of its training on injected and simulated windows holds synchronous activity with a diffuse part, so where a window cannot show whether there is some, F0 leaves room for it. On held-out GFP a constant factor explains about 60% of its larger error.

**Which branch carries what** (2026-12-31). One branch's features were swapped between two versions of the same held-out GFP recording, without and with an added change, or one branch was held at its mean over 2.4 s. The change that F0 follows, % (two trial-paths, the 4 parts with most sources of each; changes within 2.4 s):

| swapped | synchronous activity, at the sources | the same, other bright pixels | brightness changes | depth changes |
|---|---|---|---|---|
| everything | 5.6 | 33 | 73 | 80 |
| pooled same-frame features only | 5.3 | 28 | 25 | 4 |
| half-planes only | 2.3 | 10 | 6 | 2 |
| past and future only | -1.8 | -4 | 30 | 10 |
| slow brightness only | 0.0 | 0.1 | 8 | -0.1 |
| depth only | 0.0 | 0.8 | 0.0 | 63 |
| everything but the pooled features | 0.4 | 6 | 48 | 76 |

- **What F0 still takes up of synchronous activity comes through the pooled same-frame features.** They give the brightness around a pixel, up to the whole window, frame by frame. The field's brightness was made slow, this route was not. In `WISC_TEST_REC_2` (trials 78 and 84, both paths, the most active parts) F0 follows 7.8% of the slow waves, and 1.2% with the pooled features held constant.
- **On GFP they are worth little now:** held constant, the 8-frame error rises from 96.76 to 96.92 (mean image: 100); the depth features held constant: 98.92; the half-planes: 96.78. (A branch's mean over 2.4 s holds the frames themselves, so this test flatters the held version a little.)
- **The slow brightness is hardly used** (its gates: 0.12 and 0.15), and all gates are nearly constant in time (SD 0.00 to 0.02).


### The field's shared changes are fitted first, the network estimates the rest (2026-12-31)

Why: the `depth` network still finds the field's depth, shift and slow brightness inside the network, from half-planes, pooled same-frame features and an input fit. The pooled features are the route by which synchronous activity still reaches F0 (the table above), and the result is one F0 in which the parts cannot be told apart. The size of a spine is one of those parts. On the two held-out GFP recordings a plain fit, with nothing learned, explains as much of what is not photon noise as the best trained network (8-frame means, lit pixels, 890919 / 895958): v1 5.2 / 11.2%, v2 16.6 / 19.1%, `depth` 14.8 / 16.9%, the fit alone 19.7% (mean of both).

**The model** (`--field_fit`, `fieldfit.py`, `ModelConfig.field_fit`):

F0 = mean image x (1 + motion + slow brightness) x own change

| part | what it means | from | how fast | in F0 |
|---|---|---|---|---|
| field | light of the whole field: blood, laser power, bleaching | all quiet pixels | slower than about 3 to 6 s | yes |
| near | the same, blotchy: a vessel, uneven bleaching, a part of the laser's line | quiet pixels within about 12 px, outside the 3 x 3 cells of 4 px about the pixel | slower than about 3 to 6 s | yes |
| motion | depth, shift (2), focus, stretch, shear and rotation (4) | all quiet pixels, with the stack's depth image | every frame | yes |
| own | what one structure does by itself: size, expression, its own bleaching, steady glutamate at it | the network | seconds and slower | yes |
| fast shared | brightening of the field within less than about 3 s | all quiet pixels | every frame | no, saved beside it |

- The network reads the movie divided by the fit, and F0 is its output times the fit. It has no half-planes and no pooled features: only past and future outside the blind window, the maps, and the two parts of the fit at the output pixel (each with a gate, `head_fit`). 309,542 parameters (`depth`: 437,698).
- **Blind spot.** Each tile of 16 px has a fit of its own, without the pixels in it and within 4 px around it, at all frames. The network's inputs are divided by the fits of its neighbours, at least a blind window away; doubling one value changes those by at most 0.006% (GFP recordings; photon noise of a pixel: 30% and more).
- **Gates.** Each course is fitted from two halves of the field that share no pixel; their agreement weighs it, its slow and its fast part separately. On GFP: depth 0.70 fast and 0.97 slow, focus 0.74 and 0.82, brightness 0.36 and 0.76, stretch and shear 0.1 to 0.6.
- **Files.** `fieldfit.read_components` gives the courses and the parts of any pixel's baseline from a baseline file.

**Slow brightness is a level, not an average.** With an average over 0.5 s the fit alone followed 12.9% of the slow waves of `WISC_TEST_REC_2`, about as much as the whole `depth` network: many synapses only ever add light. `lower_level` weighs values above the level by `LOW` and those below by 1 - `LOW`. Mean over the test trials, %:

| `SLOW` (frames), `LOW` | slow waves followed | GFP explained | known brightness changes followed |
|---|---|---|---|
| 40, 0.5 (average) | 12.9 | 20.1 | 97.4 |
| 60, 0.1 | 4.5 | 19.6 | 95.6 |
| 80, 0.1 | 2.6 | 19.5 | 94.8 |
| **80, 0.2** | **2.8** | **19.7** | **95.4** |
| 100, 0.1 | 1.6 | 19.4 | 93.9 |

**Which change goes where.** One known change at a time was added to real GFP trials (8 trial-paths of the two held-out recordings), % of it found in each part of the fit:

| added | field | near | motion | fast shared | left for the network, or activity |
|---|---|---|---|---|---|
| whole field, periods of 3 and 7 s | 69 | 2 | 0 | 28 | 2 |
| blotches of 15 px, 4 to 10 s | 8 | 47 | 2 | -1 | 45 |
| bands of rows, 4 to 10 s | 19 | 27 | 1 | 10 | 43 |
| depth | 0 | 0 | 98 | 0 | 2 |
| shift | 0 | 0 | 95 | 0 | 5 |
| focus | 0 | 0 | 96 | 0 | 4 |
| stretch and shear | 0 | 0 | 89 | 0 | 11 |
| one spine in ten grows by 30% | 0 | 0 | 0 | 0 | 100 |
| 30 spines grow, one by one | 5 | 0 | 0 | -1 | 95 |
| 30 spines grow, all at once | 7 | 0 | 0 | -1 | 94 |
| events at 30 spines at once | 0 | 0 | 0 | 4 | 96 |
| the same with 10% over the whole field | 0 | 0 | 0 | 15 | 84 |
| the same as bursts of 0.4 s | 1 | 0 | 0 | 18 | 81 |

Not separable: what brightens all pixels alike is brightness by definition (bleaching and laser power look the same; if all spines grow, about 7% of it goes to the field); size, expression and steady glutamate of one spine have the same shape; shared light with periods of about 2 to 5 s lies between the slow and the fast part.

**Growth.** The networks so far do not follow a spine that grows: of known growth of single spines within a trial (15 to 45%, 60 per field) F0 of v2 follows 4%, that of `depth` 6% (6 and 9% with synchronous events and depth changes added). No training data showed any. `--virtual_growth 0.5`: in that share of the simulated trials 20 to 120 single small structures grow or shrink. They lie on the pixels that the recording images: at first they were drawn over the whole grid, of which a recording with many small regions images some 5%, and 0.1 to 0.4% of a training window's lit pixels changed, with this 16% (04dbaee; a training without it was stopped after an hour).

**Fast shared brightness: light or activity?** (the user's question, 2026-12-31) Light changes every pixel by the same fraction, synchronous activity the synapses more than the tissue between them. So the active spots' brightness beyond that of the quiet tissue (A) holds no light, and what of the quiet tissue's fast brightness (q) goes along with A is activity. Tested by frequency band, with what two halves of the field share as signal (scripts: scratch `sync/`):

- In `WISC_TEST_REC_2` q and A go together (0.4 to 5 Hz, correlation without photon noise 0.7 to 1.2). If F0 took all of q it would follow 45 / 29% of the active spots' slow waves (path 1 / 2), with the part that goes along with A taken out 9 / 1%, as now (q left out) none by this route.
- On GFP they are unrelated, and q is mostly not shared by the two paths above 0.4 Hz (correlation -0.5 to 0.4; below it 0.5 to 0.85), so little of it is the laser.
- With weaker synchronous events (the sets with known truth, 10% at the sources) F0 would rise by 2.9% with all of q and by 1.5% with the split; with the pixels of the actual sources in A 2.2 and 0.7%. If the sources' course were known without noise nothing would be left (-0.02%): the photon noise of the active pixels is the limit.
- In return F0 would get 50 to 60% of the fast light changes (its error there falls from 1.6 to 0.8% of the level).

So q stays outside F0. A split after source extraction was dropped: activity depends on F0 too nonlinearly to correct it there (the user, 2026-12-31). The network itself cannot use the cue for fast changes: it does not see the output frame.

**Synchronous activity has an image of its own** (`synchrony.py`, map `sync_rel`; the fit's tenth image; the user, 2026-12-31: the light should hold the brightening that happens everywhere, without being swayed by synchronous synaptic activation). The lower level ignores bursts, but of activity that is added for 4 s the light took up 31 to 57% of its size at the spots. Pixels tell the two apart: in the Wisconsin recordings the tenth that follows least has 0.2 to 0.3 of the active spots' change, the tenth that follows most more than 1.

- **How far each pixel follows** is learned from the recording's other trials, from the three shared time courses that each statistics file holds already (no movie is read): the regression of each pixel on the active spots' course faster than about 2 s, after depth, shift and focus. What is learned fast is used for activity of any duration. The even and the odd trials agree with a correlation of 0.64 to 0.95 in six paths of sensor recordings, and mostly less than 0.35 on GFP. Without agreement (0.4), with fewer than four other trials, or where the activity hardly changes (an SD of 1.5% of the course below) there is no map, and the fit is the one without it.
- **The trial's own shared courses and weights enter at no step.** At first they did by a detour: the response to depth that is taken out of the other trials was learned from all of them (Copilot's review of #119). Now it is learned without the trial that the map is for. The maps change by 1 to 8% of their SD (correlation at least 0.997), and a recording's first map takes 13 to 30 s instead of 6 to 8 s, each further one 0.3 s. The trial's averages over all frames (mean image, skewness, photon noise) do enter, as they do in the fit and the network.
- **Fast light does not count as activity** (since 6bd2a67; Copilot's review of #119). The course that the pixels are compared with was the active spots' mean, which holds the light as well: with light that flickers as much as the spots change, the map came out at twice its size (now within 15%, a test). Now it is the spots' mean less the quiet pixels' mean, in which light cancels. In recordings the light is small beside the spots' activity: in seven paths the pattern stays (r 0.96 to 1.00), the mean at the quiet pixels falls by 0.01 to 0.09. The results hardly change: of 4 s of activity the light takes 5 / 10 / 15 / 21% in the four rows of the table below (before 4 / 9 / 14 / 19%), and F0 of `fitc` follows 1.2 / 1.1% and 13.4 / 10.3% of the slow waves (before 1.1 / 1.1% and 13.1 / 9.7%). Whether there is enough activity for a map is judged by the same course (Copilot's review of 25075ea): judged by the spots' own change, a field with light that flickers by 6% and activity of 0.5% got a map, at 1.7 times its size. Its SD is 2.8 to 7.2% in seven paths of sensor recordings and 0.3 to 1.2% in four of GFP, so the limit is 1.5%; the maps of these recordings stay as they are.
- **Each half of the field is fitted from the pixels that it has, in every frame** (Copilot's review of 63adcd1). How far the halves agree sets how far the courses are trusted. Before, a half that lacks pixels was fitted as if it had all of them, and where one half lacks more than the other this passed for noise. In 22 trials of two recordings with slow waves, GFP and two sensor mice, 12 to 76% of the frames lack some quiet pixels, but rarely more than 5% of them, and as many in both halves: the fitted motion changes by at most 0.06% of the mean image (its SD is 3 to 10%), the trust by at most 0.01. The brightness around a pixel, too, is now what is left after the motion at the pixels that have data there (Copilot's review of bc3e76e): before, a gap of pixels that go with the motion in another way than those around them left some motion in it. In the same trials it changes by 0.002 to 0.08% of the mean image (its SD is 1 to 3%). The evaluations above and below were made without these two.
- **The course** comes from how neighbouring pixels differ: from the map without its average over 12 px. With the whole map a band of rows or a patch that changes in brightness looked like activity where the map is high: known changes of 8 to 10% came out with an error of 48 to 60% of their size. Now 37 to 51%, without any map 35 to 51%; over the whole field 13 and 12%.
- It is taken out of the brightness as far as the two halves of the field agree on it, and given as the course `synchrony`. It is not part of F0.

Without -> with the image:

| trial-paths of | 4 s of activity taken for light | slow waves in the light | rise of the light in busy frames |
|---|---|---|---|
| `WISC_TEST_REC_2`, path 1 (4) | 57 -> 4% | 2.7 -> 0.9% | 0.2 -> -0.6% |
| `WISC_TEST_REC_2`, path 2 (3) | 39 -> 9% | 1.8 -> 0.3% | 0.2 -> -0.6% |
| `WISC_TEST_REC_3`, path 1 (2) | 31 -> 15% | 2.7 -> 0.6% | 0.6 -> 0.2% |
| `WISC_TEST_REC_3`, path 2 (2) | 33 -> 20% | 3.9 -> 1.2% | 1.3 -> 0.0% |

On the GFP sets (4 trials each) there is no map, and the results are the same as before. The network needs no new training for this: what it reads changes only where activity lasts.

**What it does not solve:** activity that lasts at a single spine looks like growth, and the network's own part may follow it.

**The training** (`fit`, code 04dbaee): warm start from `depth` with `--init_drop` (the parts that this network lacks are left out) and `--field_fit --norm_channels --virtual_growth 0.5`, otherwise as `depth`. Criteria, set before it:

| | `depth` | to pass |
|---|---|---|
| slow waves that F0 follows, `WISC_TEST_REC_2` / `_3` | 15 to 16 / 26 to 31% | at most 10 / 20% |
| F0's rise at the sources in synchronous events | 0.73 to 0.75% | at most 0.5% |
| known depth and brightness changes followed | 87, 88% | at least 85% each |
| growth of single spines followed, within a trial | 6 to 9% | at least 50% |
| held-out GFP, 8-frame error (100: mean image) | 99.43 / 98.60 | no higher |
| truth minus F0 on GFP | 1.10 / 1.23% | no more |
| false sources; injected sources found | 0; 240 of 240 | the same |

**Further training** (`fit2`). In the training of `fit` the GPU waited for data 78% (stage 1) and 66% (stage 2) of the time: the injected and the simulated trials are rendered over the whole field since the field is fitted, and only one window of 102 x 102 px was used of it. Changes, none of which changes what a window holds (single items differ by less than the rounding of half precision):

- `--places 3`: a rendered trial's windows are cut from three places of its field, in turn, and twelve windows are taken of each trial instead of three or four. Most of the time goes into the whole field (photons, registration, the fit's sums).
- Steps of the rendering that took longest: the fit's sums of whole-field movies (5.5 -> 0.3 s), filling unimaged pixels (5-16 -> 0.2 s), the injected sources' expected photons only where the footprints are, the moments only at pixels with data (9% of a window in some recordings).
- Workers keep only the pixels with data of a rendered trial, and 12 instead of 32 open trials (at the end of `fit` the host memory was 92% full).

A window takes about a quarter of the time. `fit2` starts from `fit`'s last weights with the same data, losses and learning rates, for 3.6 and 3.0 h (`fit`: 2.9 and 1.9 h); `--lr_by_time` lets the learning rate fall by the clock, as the steps per hour are not known. `--ema 0.999`: a step sees two windows, and the level of F0 moved by 1 to 2% between the last checkpoints of `fit` and `depth` in all validation sets alike; validation and the checkpoints now hold an average over about a thousand steps.

### Results of `fit` (2026-12-31)

`fit` (assets f0s9_fit_s1, f0s9_fit_s2; the last checkpoint, stage 2 step 1215; predicted with cd8ae25, where the fit has the image of the synchronous activity) against `iGluSnFR4f_80Hz_v2` and `depth`. The criteria were set before the training.

| | v2 | `depth` | `fit` | to pass | |
|---|---|---|---|---|---|
| slow waves that F0 follows, `WISC_TEST_REC_2`, path 1 / 2 | 59 / 55% | 15 / 16% | 0.9 / 1.0% | 10% | yes |
| the same, `WISC_TEST_REC_3` | 62 / 53% | 31 / 26% | 11.8 / 8.7% | 20% | yes |
| F0's rise at the sources, synchronous bursts / up-states | 1.92 / 1.89% | 0.73 / 0.75% | -0.11 / -0.14% | 0.5% | yes |
| share of the activity beside the sources taken into F0 | 73 / 81% | 30 / 36% | -2 / -2% | | |
| known change with depth followed (error left) | 80 (42)% | 87 (37)% | 80 (37)% | 85% | no |
| known change of brightness followed (error left) | 88 (45)% | 88 (35)% | 82 (31)% | 85% | no |
| size of injected events, all / small ones (1: right) | 0.93 / 0.73 | 0.97 / 0.79 | 1.00 / 0.85 | | |
| growth of single spines followed, within a trial | 4 to 6% | 6 to 9% | 3 to 6% | 50% | no |
| held-out GFP, 8-frame error, 890919 / 895958 (100: mean image) | 99.27 / 98.21 | 99.43 / 98.60 | 99.42 / 98.44 | 99.43 / 98.60 | yes |
| truth minus F0 on the same recordings without events | 0.08 / 0.22% | 1.10 / 1.23% | 1.56 / 1.68% | 1.10 / 1.23% | no |
| false sources / injected sources found, of 240 | 0 / 240 | 0 / 240 | 0 / 240 | the same | yes |
| a copy of 847983 with dim sources: sources found, of 219 | 140 | 143 | 143 | | |
| held-out sensor mice, 8-frame error at sources against the mean image | -4.73% | -5.35% | -5.46% | | |
| truth minus F0, simulated trials without activity, at sources / the same with a third of the photons | 0.4 / 1.5% | 1.3 / 3.3% | 2.1 / 4.5% | | |
| F0's rise at sources in real synchronous moments (three held-out recordings) | | 2.5% | 1.1% | | |

- **Synchronous activity stays out of F0**, the aim of this design, in the test sets and in Kort's recordings, and the events keep their size.
- **The growth of a single spine is not followed** by any network, although half of the simulated trials of this training held growing structures. What a trial cannot tell, a recording can: between trials the mean images show it, which is where the change of a spine's size is to be measured.
- **Sudden changes of light are followed less well**, for two reasons. What the whole field does within less than about 3 s is kept beside F0 (`fast`), not in it. And a change of light need not look like one: in `WISC_TEST_REC_3` a dimming ends within 2 s, and the signal over F0 then varies by 6.0 to 6.6% (SD) within 10 s (v2 1.8%, `depth` 2.5 to 3.1%), with the right level before and after. The fit read this jump as synchronous activity (by 65 and 41% of the image `sync_rel`, the field's brightness by 3 and 4%), because it is distributed like it: the tenth of the pixels that follow synchronous activity most brightens by 36 to 45%, the tenth that follows it least by -10 to -5%. Red does the same (-13 to 38% and -2 to 27%; without 14% of green in it -14 to 30% and -1 to 20%), so it is not activity alone: what is in focus brightens and the haze between it hardly. Green alone cannot tell the two apart. A second channel without activity could.
- **F0 is lower than with the networks before, where nothing is active**: by 1.6% on GFP, 2% in simulated trials and 4.5% at dim sites. In windows with activity it is right. The network cannot be sure that a site is silent and keeps some distance; the distance has grown from v2 to `depth` to `fit`. It makes no events smaller (the table), which is why it stays as it is (the user: rather a little low than high).
- **Time for a prediction.** On the T4 it is a quarter shorter per trial than with v2, after a setup that runs once per imaging path. 776270_2025-01-07, E1T18 to E1T22, both paths (1933 frames; 49 and 40 thousand pixels), c88103c with `--fast --prefetch 2`, seconds in the network step:

  | | v2 | `fit` |
  |---|---|---|
  | per trial, both paths (mean of the last four) | 108.5 | 82.5 |
  | of it the network's layers | 113.0 | 48.0 |
  | once per recording, both paths | 165 | 195 |

  The layers' timers overlap, so their sum can exceed the step. Files are read and written beside the network; no trial but the first waited for them. On the L40S the held-out GFP sets (24 minutes, two paths, four sets) take 30.5 minutes, v2 30.2: there the layers are quick (2.0 s per path and trial, v2 4.3), and the rest of the step takes up the gain. That rest is the fit: making it, dividing it out of the movie and multiplying it back run on the CPU (about 3 of 9 s for a trial of 1482 frames and 16 thousand pixels on the 4060 Ti). On the T4 up to 35 s per trial could still be saved there, until reading and writing the files (about 50 s) set the pace. An earlier version of this line gave these two times as the T4's.

  Since then (8d905bc and the commit after it, 2027-01-01) the workers that prepare a trial make the fit too, the GPU divides and multiplies by it, and two workers write. The same ten trial-paths on the T4, seconds:

  | | v2 | `fit`, before | `fit`, now |
  |---|---|---|---|
  | network step per trial, both paths (mean of the last four) | 108.5 | 82.5 | 47 |
  | until the first trial's network step starts, and the step's own setup | 55 + 165 | 54 + 195 | 163 + 8 |
  | the whole prediction, five trials | 798 | 699 | 442 |

  After the setup the GPU waits for no file. The fit is the same bit for bit, F0 to float16 rounding (at most 0.1% in any value, no shift of the mean). On the 4060 Ti four trial-paths of a GFP recording (1482 frames, 16 thousand pixels) take 70 s in place of 106 s. What is left of the setup is the image of the synchronous activity, made once per path from the statistics of the other trials.

- **What is left of slow waves in F0 comes with the motion**, and part of it is motion. In `WISC_TEST_REC_3` the depth was fitted from the green and from the red channel alone. Path 1: both give the same course (correlation 0.93 slower than 2 s, 0.85 between 0.2 and 2 s), and in the busiest 5% of the frames both move by -0.10 um: the tissue moves with the activity. Path 2: in those frames only green moves (+0.042, red -0.010), and between 0.2 and 2 s the two are unrelated: there a part of the activity is read as a change of depth.

**How much of the fitted motion F0 keeps.** The fit alone follows 94 to 95% of the known changes, the network's gates take 12 to 15% of it back, at all speeds. They start at 1 and fall through the whole first stage to 0.80. What the movies say (regression of the movie on the fit's motion, which the movie's own pixel does not enter):

| | movie per fitted motion | F0 per fitted motion |
|---|---|---|
| held-out GFP, brighter half / dimmer half of the pixels | 0.99 to 1.05 / 0.83 | 0.75 to 0.87 |
| held-out and external sensor recordings | 0.84 to 1.14 (`WISC_TEST_REC_3` 1.1 to 1.6) | 0.75 to 0.87 |
| two training recordings, one trial each (GFP 847983; 780125), brighter half | 0.74 to 1.10, mean 0.93 | 0.79 to 0.87, mean 0.82 |
| injected GFP windows / simulated trials of the training | 0.92 / 0.82 to 0.90 | 0.80 to 0.85 |

So F0 keeps about 0.1 too little of it. The gate of the slow brightness is right (the movies follow 0.6 to 0.85 of it, the gate lets 0.75 to 0.8 through). It is not the error of the simulated depth images, as thought at first: with one as small as in recordings (`--virtual_depth_error 0.6`: 10% of the image's variance in place of 35%; GFP 11%) the truth per fitted motion stays 0.90. More likely are the loss, in which the many dim pixels count as much as the bright ones, and the windows whose other trials are hidden (`--others_drop 0.2`: there the fit's motion is right by 0.91 only).

**The correction: a constant.** Two ways were tried, both set from training recordings only:

- The gates trained again with everything else kept (`fitg`: `--only head_fit`, 198 steps, the depth image as good as a real one, no hidden trials): they did not rise, F0 then keeps 0.80 of the motion in place of 0.85 (injected GFP windows, truth 0.92).
- 0.1 added to the gate of the motion everywhere, F0 times exp(0.1 x motion): `slap2-f0 average fitc.pt fit.pt motion_gate_add=0.1`. F0 keeps 0.95 and, in simulated trials, 0.91 (truth 0.92 and 0.82). All local tests again (`fitc`):

| | `fit` | `fitc` | to pass |
|---|---|---|---|
| known change with depth followed (error left) | 80 (37)% | 89 (36)% | 85% |
| known change of brightness followed (error left) | 82 (31)% | 82 (33)% | 85% |
| slow waves that F0 follows, `WISC_TEST_REC_2`, path 1 / 2 | 0.9 / 1.0% | 1.1 / 1.1% | 10% |
| the same, `WISC_TEST_REC_3` | 11.8 / 8.7% | 13.1 / 9.7% | 20% |
| F0's rise at the sources, synchronous bursts / up-states | -0.11 / -0.14% | -0.10 / -0.14% | 0.5% |
| F0's rise at sources in real synchronous moments | 1.1% | 1.2% | |
| size of injected events, all / small ones | 1.00 / 0.85 | 1.00 / 0.85 | |

With it the change with depth passes, at the cost of a little more of what comes with the motion in slow waves.

**Sources extracted with each F0** (`giant silo`, GIAnT-Python 0f390a8, `WISC_TEST_REC_3`, 21 trials of 20 s with slow waves, activity in channel 2; `wisc_ext/silo3_cmp.py`). The same sources (30 and 57 that all three runs found within 1.5 px), dF/F0 of the least-squares traces, medians of the sources, path 1 / 2:

| | v2 | `depth` | `fitc` |
|---|---|---|---|
| sources found | 34 / 67 | 34 / 66 | 33 / 71 |
| dF/F0 in synchronous moments (the 5% of frames with the highest mean of all sources) minus calm ones (lowest 30%) | 0.23 / 0.18 | 0.30 / 0.24 | 0.33 / 0.28 |
| a source's own peaks while the others are quiet | 2.72 / 2.40 | 2.73 / 2.39 | 2.63 / 2.34 |
| correlation with the other sources' mean, 0.4 to 3 Hz | 0.01 / 0.02 | 0.07 / 0.08 | 0.11 / 0.11 |
| F0 in synchronous moments against calm ones | +11.5 / +8.2% | +5.8 / +3.2% | +2.2 / 0.0% |
| dF/F0 in calm moments | 0.00 / 0.03 | -0.02 / 0.02 | -0.03 / 0.01 |

With v2 the traces of the sources are all but independent of each other, as Kort reported: F0 takes what they share. With `fitc` it stays in the traces. Isolated events have the same size with each. In the calm moments of path 1 the traces lie 3% below zero, so F0 is a little too high there.

### Further training (2027-01-01)

`fit2`: `fit` trained on from its last weights with the same recipe, about four times as long: 4372 and 3781 steps in place of 1535 and 1215, twelve windows at three places of every rendered trial (`--places`), the learning rate by the clock, the weights averaged over about a thousand steps (`--ema 0.999`; assets f0s9_fit2_s1, f0s9_fit2_s2; cd8ae25). It keeps as much of the fitted motion as `fit` did (0.84, in simulated trials 0.79), so it gets the same constant: `fit2c`.

**The losses had already levelled off.** Validation, `fit` -> `fit2`: injected GFP windows 0.9707 -> 0.9705, real ones 1.1351 -> 1.1351, simulated trials 0.0064 -> 0.0061 (between 0.0060 and 0.0064 during `fit`).

| | v2 | `depth` | `fitc` | `fit2c` | to pass |
|---|---|---|---|---|---|
| held-out GFP, 8-frame error, 890919 / 895958 | 99.27 / 98.21 | 99.43 / 98.60 | 99.39 / 98.39 | 99.15 / 98.13 | 99.43 / 98.60 |
| truth minus F0 on the same recordings without events | 0.08 / 0.22% | 1.10 / 1.23% | 1.55 / 1.65% | 0.72 / 0.85% | 1.10 / 1.23% |
| four local trials of each, brighter half of the pixels: 8-frame error | 98.4 / 98.2 | 98.6 / 98.5 | 98.2 / 98.2 | 98.0 / 98.0 | |
| the same with each trial's level set right by one factor | 98.3 / 98.2 | 98.4 / 98.4 | 97.9 / 98.0 | 97.9 / 98.0 | |
| slow waves that F0 follows, `WISC_TEST_REC_2`, path 1 / 2 | 59 / 55% | 15 / 16% | 1.2 / 1.1% | 1.7 / 1.1% | 10% |
| the same, `WISC_TEST_REC_3` | 62 / 53% | 31 / 26% | 13.4 / 10.3% | 13.2 / 10.0% | 20% |
| there, signal over F0 at active pixels in calm moments, mean of the four paths | -0.3% | -0.6% | -0.6% | -2.7% | |
| F0's rise at the sources, synchronous bursts / up-states | 1.92 / 1.89% | 0.73 / 0.75% | -0.10 / -0.14% | -0.09 / -0.14% | 0.5% |
| known change with depth followed (error left) | 80 (42)% | 87 (37)% | 89 (36)% | 88 (36)% | 85% |
| known change of brightness followed (error left) | 88 (45)% | 88 (35)% | 82 (33)% | 75 (37)% | 85% |
| size of injected events, all / small ones | 0.93 / 0.73 | 0.97 / 0.79 | 1.00 / 0.85 | 1.00 / 0.85 | |
| growth of single spines followed | 4 to 6% | 6 to 9% | 3 to 6% | 3 to 5% | 50% |
| F0's rise at sources in real synchronous moments | | 2.5% | 1.2% | 1.2% | |
| false sources / injected sources found, of 240 | 0 / 240 | 0 / 240 | 0 / 240 | 0 / 240 | the same |
| a copy of 847983 with dim sources: sources found, of 219 | 140 | 143 | 142 | 143 | |
| held-out sensor mice, 8-frame error at sources against the mean image (without the constant) | -4.73% | -5.35% | -5.46% | -5.28% | |
| target minus F0 there, all eight mice (without the constant) | -3.2% | -2.0% | -1.3% | -2.1% | |
| truth minus F0, simulated trials without activity, at sources / with a third of the photons (without the constant) | 0.4 / 1.5% | 1.3 / 3.3% | 2.1 / 4.5% | 1.6 / 3.5% | |

- **What the longer training changed is the level**: F0 is 0.8% higher on GFP and about 2% at active pixels of sensor recordings. On silent GFP that halves what F0 lacks and lowers the error; with the level set right the two have the same error, lower than that of v2 and `depth`.
- At the active pixels the higher level is too high: in calm moments the signal lies 2.7% below F0, with `fitc` 0.6%. At the sources of eight mice F0 lies 2.1% above the target (`fit` 1.3%). And it follows known changes of brightness less.
- **`fitc` is the candidate**, by the rule that F0 is rather a little low than high. More training of this kind is not worth its hours.

**Released as `iGluSnFR4f_80Hz_v3`** (2027-01-01, the user's decision): `fitc`, sha256 c4ce6623..., the current network for iGluSnFR4f in place of `iGluSnFR4f_80Hz_v2`.

### What the network adds to the fit, and its window (2027-01-01)

**The fit alone against the network** (`fitc`, released as `iGluSnFR4f_80Hz_v3`). "Fit alone": mean image x fit. "Fit + median": also times each pixel's running median over 4 s of 8-frame means, the kind of baseline that SILo makes without a network.

| | mean image | fit alone | fit + median | `fitc` | v2 |
|---|---|---|---|---|---|
| F0 at known sources of a copy of 847983, % too high (median), activity 1 to 3% of the level (n = 188) | 1.8 | 1.8 | -4.6 | -0.5 | 0.9 |
| activity 3 to 10% (309) | 5.5 | 5.5 | -2.2 | -2.3 | -1.0 |
| activity 10 to 30% (320) | 15.5 | 15.5 | 1.1 | -3.7 | -3.0 |
| activity above 30% (181) | 50.0 | 50.0 | 4.4 | 0.8 | 8.0 |
| signal over F0 at active pixels in calm moments, `WISC_TEST_REC_2`, path 1 / 2, % (0: right) | -11.0 / -7.6 | -10.8 / -7.5 | 5.3 / 12.5 | 1.0 / -1.7 | 1.7 / -1.1 |
| the same, `WISC_TEST_REC_3` | -8.6 / -6.3 | -7.4 / -5.8 | 16.3 / 11.1 | -1.7 / 0.0 | -1.3 / -0.4 |
| held-out GFP, brighter half of the pixels, 8-frame error, 890919 / 895958 | 100.42 / 100.26 | 97.98 / 98.14 | (sees the frame itself) | 98.16 / 98.22 | 98.36 / 98.22 |
| the same with each trial's level set right | 100.41 / 100.26 | 97.97 / 98.14 | | 97.91 / 98.00 | 98.34 / 98.22 |
| truth minus F0 there | 0.1 / 0.1% | 0.0 / 0.0% | 3.6 / 4.1% | 1.8 / 1.8% | 0.4 / 0.3% |
| known change with depth / of brightness followed | 0 / 0% | 95 / 95% | 95 / 99% | 89 / 82% | 80 / 88% |
| sources found in the copy of 847983, of 219 (none false) | | 142 | 140 | 142 | 140 |

(847983 was among the GFP recordings of the training; the others were not.)

- **The network's work is the level of active pixels.** The mean image holds the activity, and the fit does not take it out: F0 is too high by as much as the source is active. The network brings this to within 4%.
- **Where nothing is active it adds next to nothing**: 0.06 to 0.14 points of error with the level set right, against the 2.1 to 2.4 points of the fit, and it puts F0 1.8% too low. It follows known changes less than the fit does.
- **Which sources are found does not depend on it** (one recording with injected events).
- **A running median is no replacement**: with few photons the median lies below the mean, by 2 to 5% on GFP and 5 to 17% in the sensor recordings, where the photons are fewer.

**The window in time.** It was taken over from the networks before: frames 9 to about 270 (3.3 s) on each side of the output frame. No other length was trained for the networks that fit the field first. What can be tested without a training: the frames further away than K are hidden (blocks of 32 frames, seven trial-paths; the fit and the maps stay those of the whole trial).

| frames seen on each side, K | 16 | 32 | 64 | 128 | all |
|---|---|---|---|---|---|
| held-out GFP (3), 8-frame error with the level set right (fit alone 97.67) | 98.01 | 97.87 | 97.75 | 97.66 | 97.60 |
| F0 against that with all frames, mean: GFP | +0.5% | +0.1% | -0.1% | 0.0% | 0 |
| sensor recordings (4; brighter half of the pixels) | +2.6% | +1.2% | +0.1% | -0.1% | 0 |
| the same, RMS: GFP | 2.7% | 2.1% | 1.5% | 0.9% | 0 |
| sensor recordings | 7.0% | 5.0% | 3.3% | 2.0% | 0 |

- The level is settled with 64 frames (0.8 s) on each side. Further frames make F0 less noisy, by less with each doubling (0.14, 0.12, 0.09, 0.06 points), so twice the window would bring a few hundredths of a point.
- The mean image and the maps come from the whole trial, and the fit sees all frames: the window only concerns what a pixel does by itself.
- The network was trained with all frames, so a network trained with a short window may do better than these numbers.

### How much faster would a smaller network be? (2027-01-01)

Times of `iGluSnFR4f_80Hz_v3` after the speed-up, on the T4 of the stage capsule (776270, five trials, seconds per trial, both paths together):

| | s per trial |
|---|---|
| GPU (past branch 17.0, future branch 12.9, fusion 12.8, fit and pixel statistics 2.7, other) | 47 |
| loading, path 1 / path 2, each in its own process | 40 / 23 |
| writing (52 s of work, two processes) | 26 |

- **With today's loading a smaller network gains at most 15%** (47 to 40 s): the process that loads path 1 is the next limit, right behind the GPU.
- The network itself would get faster: with half the width (80 thousand weights in place of 310 thousand) the layers take 0.53 of the time, with a quarter (21 thousand) 0.35 (GeForce RTX 4060 Ti, random weights). The GPU's 47 s would become about 27 or 19 s. To see that, two loading processes per path and a third one for writing are needed (about 16 and 17 s per trial), if the capsule's memory and disk keep up.
- Not tested: whether a smaller network is as good.

### Do the predicted SDs mean the right thing? (2027-01-01)

z = (movie - F0) / SD, where F0 is first scaled per pixel so that its level is right: the question here is the SD alone. (The SD describes the noise of one pixel in one frame around the true F0. It holds neither the error of F0 nor the photons of an event.)

| | held-out GFP (eight trial-paths), v3 | v2 | quiet pixels of `WISC_TEST_REC_2` and `_3`, v3 | v2 |
|---|---|---|---|---|
| squared residual over the predicted variance (1: right) | 0.998 | 0.996 | 0.965 | 0.931 |
| the same in fifths of the pixels, dim to bright | 0.99 to 1.00 | | 0.91 to 1.00 | 0.89 to 0.95 |
| single pixels, 5 to 95% (GFP: no more than by chance) | 0.87 to 1.10 | | 0.75 to 1.11 | 0.73 to 1.07 |
| single frames, 1 to 99% | 0.88 to 1.12 | | 0.77 to 1.25 | 0.75 to 1.13 |
| beyond 2 / 3 / 4 / 5 SD, % (normal noise: 4.6 / 0.27 / 0.006 / 0.00006) | 4.6 / 1.6 / 0.59 / 0.24 | | 4.7 / 2.3 / 1.1 / 0.57 | 4.6 / 2.2 / 1.1 / 0.55 |
| correlation of z with the next frame, 2 and 3 frames on | 0.63 / 0.26 / 0.08 | | 0.70 / 0.35 / 0.13 | the same |
| with the neighbouring pixel | 0.34 | | 0.30 | 0.29 |
| variance of sums over 3 x 3 pixels and 1 / 2 / 4 / 8 / 32 frames, over that of independent noise | 2.1 / 3.5 / 5.1 / 6.2 / 6.7 | | 1.9 / 3.3 / 4.9 / 6.0 / 6.7 | 1.9 / 3.2 / 4.8 / 5.8 / 6.5 |
| variance of the sum over the whole field in a frame, over that of independent noise | 7.5 | 2.2 | 6.4 | 2.8 |

At the sources of the test sets with known activity (squared residual after the known activity is taken out, over the predicted variance):

| mean activity of the pixel, % of the level | pixels | predicted variance with activity over that without | quiet frames | during events |
|---|---|---|---|---|
| below 3 | 8028 | 1.02 | 0.98 | 1.41 |
| 3 to 10 | 1202 | 1.09 | 0.93 | 1.49 |
| 10 to 30 | 29 | 1.29 | 0.81 | 1.63 |
| elsewhere | 12195 | 1.01 | 1.00 | 1.38 |

- **For one pixel in one frame the SD is right**: within 0.2% in variance on GFP, 3.5% too high in the sensor recordings (9% at the dimmest pixels). It follows the changes from frame to frame (motion, photon counts) better than a constant SD per pixel, or one that only grows with F0.
- **An SD is not a probability.** With a few photons per frame the noise is skewed: 1.6% of the samples lie beyond 3 SD, six times as many as for normal noise, and 0.24% beyond 5 SD.
- **Sums need their own factor.** Making the frames and registering them spreads each photon over neighbouring frames and pixels, so the noise of a sum is larger than independent noise would give: in SD 1.5 times for 3 x 3 pixels in one frame, 2.5 times over 8 frames. GIAnT-Python's calibrated event strength measures this on the recording; other uses of the SD have to do it themselves.
- **At busy sources the SD is somewhat too high**: 4% where the activity is 3 to 10% of the level, 11% where it is more, all the time and not only during events. The network takes its variance from the movie around the frame, and activity adds to it. Events at such sources get a slightly lower z, never a higher one. v2 does the same.
- **The whole field moves together more than with v2**, because v3 leaves fast shared changes of brightness in the movie and reports them beside F0. It matters for averages over many sources, not for one.

## The extent of iGluSnFR4s events

iGluSnFR4s binds glutamate more tightly than iGluSnFR4f and lets it go more slowly, so its events need not have the shape that the simulated and the injected ones were given. Measured in the registered movies of four iGluSnFR4s recordings (832049, 837963 twice, and 837962, which is held out of training and only a check), and in the same way in three iGluSnFR4f recordings (810196, 829704, 876767):

| | iGluSnFR4s | iGluSnFR4f | used so far |
|---|---|---|---|
| width of an isolated event (SD of its Gaussian footprint), registered movie | 1.73, 1.76, 1.85, 1.94 px | 1.59, 1.77, 1.80 px | |
| the same in the tissue (an event injected with 1.33 px measures 1.42) | 1.65 to 1.87 px | 1.5 to 1.7 px | 1.33 px injected, about 1.6 px virtual |
| its dF/F at 3 to 4, 4 to 5, 5 to 6, 6 to 8 px, share of the centre's | 43, 17, 8, 3% | similar | mask of real windows: to about 3 px |
| decay time constant | 133, 180, 182, 197 ms | 24 ms | 153 ms, 24 ms |
| activity of the tissue more than 8 px from every source, share of the sources' mean dF/F (`DiffuseConfig.far`) | 0 to 0.35 | 0.03 to 0.3 | 0 to 0.2 |

- **Width.** From the change of each pixel at the onsets of isolated events, pooled over a recording's events; the estimate returns known widths of 1.33 to 2.2 px within 0.03. iGluSnFR4s events are 5 to 10% wider than iGluSnFR4f's, and both are wider than the injected ones. The footprints that SILo writes cannot show this, as they end at 5 x 5 px. A single event does not light up tissue beyond about 8 px, and does not spread with time.
- **Decay.** Events chosen by a filter that holds the decay seem to last longer than they do; here they were chosen by their rise alone, which returns 152 ms for simulated 153 ms. At the end of the blind window (46 frames, 575 ms) 1 to 7% of an event is left.
- **Tissue far from the sources.** The slope of its dF/F on the sources' is 10 to 78% in iGluSnFR4s recordings and 5 to 38% in iGluSnFR4f ones, but that includes the changes of brightness and focus that both share. Those cancel in the difference between the sources and the tissue 5 to 8 px from them; the far tissue's share of the activity is then its covariance with this difference over the sources' own. In simulations it returns 14 to 22% for `far` 0.12 and 39 to 50% for 0.35, with and without brightness changes. In recordings: 45, 12, 14, 8, 7, 29, 7 and below 0% for iGluSnFR4s (per path), and 42, 9 and 4% for iGluSnFR4f.
- **Synchrony.** In 832049 events of different sources fall within 50 ms of each other 1.5 to 2 times as often as by chance over the whole field, and 2.4 to 4 times for sources 3 to 10 px apart; the excess ends after 100 to 200 ms. In 837962 and 837963 only close neighbours have any.

Options for training with this, all off by default: `--event_width_px 1.5,2`, `--event_tau_range_s 0.13,0.2`, `--diffuse_far 0,0.35`, `--sync_spread_s 0.005,0.15`, the design `slow_bursts`, and `--mask_widen_px 2`, which ends the mask of real windows at about 5 px from a source.

### Two iGluSnFR4s networks that fit the field first (2027-01-02)

Both have the design of `iGluSnFR4f_80Hz_v3` with the indicator's settings (`--gap 46 --event_margin 46 --gfpinj_tau_s 0.153`) and no iGluSnFR4f data. One thing differs from v3 because the events last longer: `--window_reach 508 --arm_rate 4`, twice the reach at half the rate.

- **`igs4sfit`** starts from the weights of `iGluSnFR4s_80Hz_v1`; 1800 + 1400 steps, 3.7 h on an L40S.
- **`igs4sext`** starts from `igs4sfit`'s and is trained as long again with the extents measured above: `--event_width_px 1.5,2 --event_tau_range_s 0.13,0.2 --diffuse_far 0,0.35 --sync_spread_s 0.005,0.15`, the design `slow_bursts`, and `--mask_widen_px 2` in stage 2.

**Simulated sets** (held-out GFP with 153 ms activity; two kinds of synchronous activity, bursts / up-states; no constant on the motion's gate):

| | v1 | `igs4sfit` | `igs4sext` |
|---|---|---|---|
| activity taken up at the sources (%), events 1.33 px wide | 26 / 24 | 0.0 / 0.4 | -0.1 / 0.0 |
| the same between the sources (%) | 93 / 93 | 0.1 / 3.1 | -0.2 / 2.3 |
| activity taken up at the sources (%), events as wide as measured | 48 / 45 | 0.1 / 0.6 | -0.2 / 0.2 |
| the same between the sources (%) | 99 / 94 | 0.0 / 2.3 | -0.2 / 1.7 |
| size of the events, 1.33 px / as measured | 0.89 / 0.75 to 0.78 | 0.99 / 0.99 | 0.99 / 0.99 to 1.00 |
| changes of depth followed (%) | 77 / 77 | 71 / 71 | 60 / 60 |
| changes of brightness followed (%) | 69 / 67 | 75 / 73 | 59 / 57 |
| F0 too low without activity (%) | 0.8 / 1.0 | 2.3 / 2.6 | 3.1 / 3.5 |

**Held-out recordings.** GFP 890919_12-16 / 895958_12-15 with injected events, and the mouse 837962. `motion_gate_add` is 0.1 for `igs4sfit`, as for v3, and 0.3 for `igs4sext`, the best of 0 to 0.3 for it in the simulated sets.

| | v1 | `igs4sfit` | `igs4sext` |
|---|---|---|---|
| GFP without events: F0 too low by (%) | 0.3 / 0.6 | 1.9 / 2.1 | 2.7 / 2.9 |
| the same: 8-frame error, % of the mean image's | 99.3 / 98.7 | 99.5 / 99.0 | 100.0 / 99.4 |
| `base`: share of a source's mean activity in F0 (%) | -16 / -21 | 1 / -3 | 10 / 3 |
| `small_busy`: the same (%) | 83 / 76 | 83 / 77 | 82 / 77 |
| false sources on GFP without events, four paths | 1 | 4 | 3 |
| injected sources found, `base`, paths 1 and 2 (%) | 100, 100 / 97, 100 | 100, 100 / 97, 100 | 100, 100 / 97, 100 |
| injected sources found, `small_busy`, paths 1 and 2 (%) | 12, 58 / 77, 67 | 20, 60 / 78, 67 | 23, 65 / 78, 68 |
| 837962: F0's rise just after isolated events, two paths (%) | 3.4 / 3.3 | 0.2 / 0.2 | 0.1 / 0.1 |
| 837962: sources found | 52 / 97 | 57 / 99 | 58 / 100 |
| 837962: size of its events, v1's = 100 | 100 / 100 | 101 / 104 | 102 / 104 |
| 837962, quiet samples: F0 below the signal at source pixels (counts) | 0.071 | 0.074 | 0.114 |

- **Fitting the field first is what keeps the activity out of F0.** `igs4sfit` already leaves nearly all synchronous activity in the signal, also at events wider than the ones it was trained with, and at the real events of 837962 its F0 no longer rises. Training with the measured extents had nothing left to improve there.
- **`igs4sext` is not better.** In the real recording the two are alike: the same sources, events within 0.5%, F0 within 0.1% (medians). It finds a few more of the small frequent events' sources (6 of 240), but follows changes of brightness less well and has F0 0.8% lower where nothing happens. One training each, so small differences may be chance.
- **More false sources than v1.** `igs4sfit`'s four all lie where the brightness changes by 36 to 71% per micrometre of depth, have an SNR of 1.0 to 1.3 and no strong events: motion in depth that F0 does not follow completely. v1 has one of them too. More of the fitted motion (`motion_gate_add` 0.2 or 0.3 instead of 0.1) removes one of the four. In simulated trials 0.2 follows depth better (90 instead of 80%) and brightness slightly less well, so `igs4sfit`'s constant stays at 0.1, with which its held-out recordings above were measured (those of `igs4sext` with 0.3; the simulated sets of the first table without a constant).
- **F0 is about 2% low without activity** (v1 0.3 and 0.6%). At the sources of 837962 an estimate from each source's own trace puts F0 5.7 / 3.8% too low for `igs4sfit`, 5.4 / 3.9% for `igs4sext` and 5.3 / 3.5% for v1, and nearly right at the most active quarter.
- **Small, frequent events still raise F0.** With independent simulated sources whose events have a dF/F of 0.2 to 1, both networks keep 78 to 93% of a source's mean activity in F0 if its events are all of one size, and 28 to 78% if their sizes vary. v1 does the same (`small_busy` above), and at real sources F0 is not too high.
- **The iGluSnFR4f network needs no new training for this.** On GFP with iGluSnFR4f activity as wide and spread as measured (1.5 to 1.7 px, far tissue 0.3), `iGluSnFR4f_80Hz_v3` takes up -1 and -2% of the synchronous activity at the sources, and events keep their size (1.00 and 1.01).

**Released as `iGluSnFR4s_80Hz_v2`** (2027-01-02, the user's decision): `igs4sext` with `motion_gate_add=0.3`, sha256 6da17558..., the current network for iGluSnFR4s in place of `iGluSnFR4s_80Hz_v1`. It is the one trained with the extents measured in iGluSnFR4s recordings. With their constants on the motion, `igs4sfit` (0.1) and `igs4sext` (0.3) follow 80 and 88% of the changes of depth, and 74 and 58% of the changes of brightness, in the simulated sets. With 0.3, `igs4sext` takes up -0.2 to 0.2% of the synchronous activity at the sources and -0.5 to 2.6% between them (both widths), and events keep their size (0.99 to 1.00).

Checkpoints written with this version have the setting `mask_widen_px`, which earlier versions of the code cannot read. The file of `iGluSnFR4s_80Hz_v2` can be given by path from commit 9656081 on; its name works from the version on that lists it (`checkpoints.RELEASED`).
