"""Blind-spot networks for the baseline (F0) and noise of SLAP2 movies.

The output at frame t never depends on any input frame within ``gap`` frames
of t (|t' - t| <= gap), at any pixel: a "slab" blind spot. It is built in,
not trained in, so one forward pass predicts every pixel and frame:

* a **past branch** sees frames <= t - gap - 1 through causal temporal
  convolutions followed by a shift of gap + 1 frames;
* a **future branch** does the same on the time-reversed input;
* both branches mix space freely within each frame (per-frame convolutions),
  which keeps the blind spot, since it only constrains time;
* the branches meet in 1x1x1 layers only.

With ``spatial_kernel=1`` the network sees only each pixel's own trace (v0 in
docs/plan.md).

**Box blind spot** (``box_radius`` >= 0, v6): the hidden set shrinks from the
slab to the box |dt| <= gap, |dr| <= box_radius, |dc| <= box_radius. Pixels
further away in row or column are visible at every frame, the output frame
included, so fast changes shared across the field (brightness, residual
motion, defocus) can be followed. Two additions see them:

* four **half-plane branches** (Laine et al. 2019): convolutions whose
  receptive field stays in rows <= r (kernel 2 x 3 with top padding, and an
  aligned half-resolution path), shifted down by box_radius + 1 rows; the
  four 90-degree rotations of the input share one trunk and together see
  everything outside the box. In time they are symmetric and short (fast
  changes; the slow ones are the slab branches' job), and they run only on
  the output frames plus their temporal reach;
* **pooled same-frame features**: for squares of half-width ``pool_scales``
  around each pixel minus the box, the fractional deviation of the movie from
  the mean image, sum(valid * (movie - mean image)) / sum(valid * mean image),
  in the output frame and averaged over the 8 frames around it (integral
  images, exact and cheap; 0 = the whole window);
* **motion features** (optional, ``motion_features``): over the same squares
  minus the box, each frame's deviation from the mean image M fitted as a
  brightness change plus a shift and a blur (a M - d . grad M + b_r d2M/drow2 +
  b_c d2M/dcol2, weighted by photon noise), and the change the shift and blur
  make at the pixel itself. Residual motion and focus changes move the
  baseline by -d . grad M + b . d2M; a shift brightens one side of a structure
  and darkens the other, which the fractional deviations average away.

Inputs to the branches (``make_inputs``): the movie, its validity flag and
three whole-trial maps (mean image, SiLo's variance factor relative to its
median over the trial's imaged pixels, and the trial's variance relative to
photon noise, which marks pixels with events). The
whole-trial maps contain every frame with weight 1/T, a negligible leak;
being constant in time they cannot say when an event happened.

At the output frame only, the fusion layers also get blind long-window
statistics of the movie: its mean and variance over gap < |dt| <= gap +
window_reach. They are computed inside the model (so the blind-spot test
covers them) and are not fed to the branches, because a context frame's
window would reach into the hidden frames. With ``edge_features`` they also
get the statistics per side (how much of the past and of the future window
has data, and each side's mean), and the baseline's and noise's corrections
get terms gated by the share of each side that is missing: near a trial edge
one side is empty (``ModelConfig.edge_features``).

**Statistics encoder** (``stats_width`` > 0): a small 2-D network over the
trial's summary maps on the window's pixels (``make_stats``: how much each
pixel varies beyond photon noise slowly and fast, the skewness of its fast
part, its own sampling, its brightness) gives a context per pixel. After
every block of every branch the features become ``h * (1 + gamma) + beta``,
with gamma and beta from a 1 x 1 layer on the context; the context is also
an input of the fusion and modulates its pointwise blocks. gamma and beta
start at 0 and the fusion's new columns at 0, so a checkpoint without the
encoder warm-starts exactly. The context is constant in time and made of
whole-trial maps, like the mean image, so the blind spot is as before. In
space the encoder reads the maps within ``STATS_REACH`` (3) px of a pixel
(three 3 x 3 layers), and a branch mixes its modulated features over its
own reach, so an output depends on maps up to the two together:
``ModelConfig.spatial_reach``, the halo a window carries, includes the
encoder's reach, rounded up to a whole number of half-resolution cells
(``ModelConfig.stats_halo``), so that the cells group the same pixels as in
a window without the encoder.

**Normalised movie channels** (``norm_channels``): every branch also gets the
movie's deviation from the mean image as a fraction of the mean image, and
in units of the photon noise of a frame value at that pixel (gain x mean
image x the pixel's variance factor), so that its first layer sees the
same numbers at a dim and at a bright pixel. Both are functions of the
frame itself and of whole-trial maps; the first layers' new columns start
at 0.

**Weighted same-frame pooling** (``pool_weights`` = K, box model with a
statistics encoder): K more sets of the pooled same-frame features, in
which every surround pixel counts with a positive weight that a 1 x 1 layer
makes from its context, sum(w (movie - mean image)) / sum(w mean image).
The network can then pool over the surround's quiet pixels only, so that
synchronous activity of neighbours does not read as a brightness change.
The weights start near 1 (the unweighted features), each weighting with
its own small random layer: K identical weightings would receive identical
gradients and stay copies of one another. The fusion's new columns start
at 0, so the output of a loaded checkpoint is unchanged.

**Same-frame estimate in the temporal branches** (``pool_to_arms``, box
model): the pooled same-frame deviation of every frame of the window
(``pooled_frames``: the surround of each pixel at ``arm_scales``,
unweighted and with each of the ``pool_weights`` weightings) is an input
of the past and the future branch. A context frame's deviation can then be
read against what its surround did in that frame: a local event stands
out, a shared brightness change does not. A pooled value at a frame
depends on that frame only, so the past branch still sees frames before the
gap only; the half-plane branches do not get these channels (a neighbour's
surround holds the pixel itself in the output frame). The weightings are
taken as they are (no gradient through these inputs; the weights learn
through the fusion's weighted features), and the first layers' new columns
start at 0.

**The field's changes fitted first** (``field_fit``): what the whole field's quiet pixels say about depth, shift, focus,
stretch and slow brightness is taken out of the movie before the network and put back into its outputs (``fieldfit``), so
the network estimates only each pixel's own change. The fit leaves a pixel's surroundings out at every frame, and nothing
in the network sees the output frame then (no box, no half-planes, no pooled features).

**Changes shared by the whole field** (``shared_change``, box model): the time courses of the field's brightness, of the
modes that the recording's other trials share, and of a shift and a change of focus, fitted in every frame to all quiet
pixels of the field outside the pixel's own box, times the pixel's own weights in them (``shared_features``). They are
inputs of the fusion and enter the baseline's correction with one gate each. With ``others_maps`` the encoder's slow
variance and shared modes also come from the recording's other trials.

Outputs, in units of the trial scale (see ``io.TrialFile.scale``):
    mu      baseline = base * exp(correction), where base = mean image +
            mix * (window mean - mean image); correction and mix start at 0,
            so the untrained network predicts the mean image exactly
    var     noise variance; in counts (gain * mu * scale + floor) *
            exp(correction), with the trial's measured gain (``stats``)

The mix is tanh-bounded to (-1, 1) and both corrections are soft-capped
(``max_log_correction``, ``max_log_var``): with unbounded heads, single
windows occasionally produced baselines tens of times too large (v2 run).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from . import lowrate
from .fieldfit import FIELDS as FIT_FIELDS
from .fieldfit import MAPS as FIT_MAPS
from .fieldfit import factor as fit_factor
from .sharedchange import GROUPS as SHARED_GROUPS
from .sharedchange import IMAGES as SHARED_IMAGES
from .sharedchange import maps_of as shared_maps_of
from .trialmaps import COUNT_MAPS, MAPS, SVD_MAPS

N_INPUTS = 5  # movie, valid flag, mean image, variance factor, log variance ratio
N_FEATS = 6  # output-frame features for the fusion layers (SlabBlindSpotNet._features)
N_EDGE = 6  # edge features (edge_features)
N_STATS = 10  # channels of the statistics encoder's input (make_stats)
CAMPBELL_DELTA = 0.05  # smooth cumulant-ratio floor under photon noise
SOFTPLUS_ONE = math.log(math.e - 1)  # softplus(SOFTPLUS_ONE) = 1: where the pooling weights start
SHARED_WIDTHS = (1, 8)  # frames over which the field's shared changes are fitted (shared_features)
N_SHARED = len(SHARED_GROUPS) * (len(SHARED_WIDTHS) + 1) + 2  # the changes, their noise, the other trials' count and flag
SHARED_START = (0.15, 0.3, 0.45, 0.1, 0.3, 0.0)
"""Where the gates of the shared changes start (brightness, modes, shift and focus over 1 frame, then over 8): what a
linear fit on the residual of ``iGluSnFR4f_80Hz_v1`` gives on held-out GFP recordings."""
SHARED_START_DEPTH = (0.0, 0.4, 0.45, 0.0, 0.4, 0.0)
"""The same with the response to depth in place of the modes: brightness over 0.5 s, depth, shift and focus over 1 frame,
then brightness over 2 s and the others over 8 frames. The baseline follows slow brightness by itself, so its gates start
at 0."""
SHARED_RIDGE = 1e-3  # added to the diagonal of the shared fit, whose images have a photon noise of one per frame
STATS_REACH = 3  # pixels of maps around a pixel that its context reads (StatsEncoder)


@dataclass
class ModelConfig:
    gap: int = 8  # frames hidden on each side of the output frame
    width: int = 32  # feature channels per branch
    temporal_dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])
    # per block; blocks after full_res_blocks run at 1/downsample resolution, so
    # their dilations count double in pixels (default reach: 23 px)
    spatial_dilations: list[int] = field(default_factory=lambda: [1, 1, 1, 1, 2, 2, 4])
    spatial_kernel: int = 3  # 1 = each pixel's own trace only
    n_inputs: int = N_INPUTS
    window_reach: int = 254  # frames beyond the gap for the blind window statistics
    max_log_correction: float = 0.7  # soft cap of |log| of the baseline correction (factor 0.5-2)
    max_log_var: float = 3.0  # soft cap of |log| of the noise correction
    # box blind spot (see the module docstring); -1 keeps the slab (v1-v5)
    box_radius: int = -1
    hp_width: int = 24
    hp_temporal_dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    hp_spatial_dilations: list[int] = field(default_factory=lambda: [1, 1, 1, 2, 4])
    hp_full_res_blocks: int = 2  # the rest at half resolution
    pool_scales: list[int] = field(default_factory=lambda: [8, 16, 32, 0])
    # one half-plane trunk for all four directions (rotated copies of the
    # input; checkpoints up to v6) or one per direction. The microscope scans,
    # so the image is not the same rotated by 90 degrees (rows are the DMD's
    # short axis; only up/down flips leave it alike): separate trunks let each
    # direction learn its own filters
    hp_shared: bool = False
    # box model only: also the local displacement and blur seen in the surround
    # (``motion_features``), as the change they make at the pixel, per pool scale
    motion_features: bool = False
    # edge features (``edge_features``): the blind window statistics per side
    # (past, future) instead of pooled only: the share of each side with data,
    # on a log scale and within edge_near frames of the gap, and each side's
    # mean relative to the mean image; and edge-gated corrections: the
    # baseline's and the noise's log corrections get g_past * e_past + g_future *
    # e_future, where g is the share of that side's window without data (0 in a
    # trial's middle) and e a head on the fused features (zero at the start, so
    # a checkpoint without them warm-starts exactly). Near a trial edge (or a
    # run of discarded frames) one side is empty; the pooled statistics say only
    # how much of the window is missing, not which side or how near, and a
    # fusion that adds up what each side saw sets the baseline 2-4% too high at
    # source pixels when the future is missing (docs/plan.md, 2026-11-22)
    edge_features: bool = False
    # used as min(edge_near, window_reach): the near span then lies within the
    # window statistics' span, which every tile's halo covers
    edge_near: int = 16
    # variance-factor input: "trial" = log of the factor relative to its median
    # over the trial's imaged pixels (``io.TrialFile``), the same in every
    # window; "window" (checkpoints up to v6) = relative to the median over the
    # window with unimaged pixels as 0, which is 0 whenever more than half of
    # the window is unimaged, so the input saturated at +3 in most windows
    varfac_norm: str = "trial"
    # memory: the first full_res_blocks blocks of each branch run at full
    # resolution, the rest at 1/downsample in space (per-frame down/upsampling,
    # so the blind spot in time is unaffected); checkpointing recomputes blocks
    # in the backward pass instead of storing their activations
    full_res_blocks: int = 1
    downsample: int = 2
    checkpoint: bool = True
    # depth without reach: pointwise (1x1x1) residual blocks, each
    # x + alpha * W2(GELU(W1 x)) with W1 widening by mlp_hidden and alpha
    # starting at 0 (ReZero), so a checkpoint without them warm-starts exactly.
    # branch_mlp follows every dilated block of every branch (more nonlinear
    # processing of the same window); fuse_blocks follows the two fusion layers
    # (more processing after the branches, window statistics and same-frame
    # context are combined). Pointwise layers see one voxel's features, so the
    # blind spot and the reach are unchanged; spatial or temporal mixing after
    # the fusion would let an output see its hidden frames through a
    # neighbour's features
    branch_mlp: int = 0
    fuse_blocks: int = 0
    mlp_hidden: int = 2
    # how the pointwise blocks start: "rezero" (alpha = 0) or "zero_out" (alpha =
    # 1, W2 = 0). Both start as the identity. With rezero, W1 and W2 get no
    # gradient until alpha moves, and warm-started from a trained model alpha
    # stayed near 0.001 in S4's deep arm, so the blocks never switched on; with
    # zero_out, W2 gets a gradient from the first step
    pointwise_init: str = "rezero"
    # statistics encoder (see the module docstring): channels of the context made from the trial's maps;
    # 0 = none. The model then needs ``stats`` (``make_stats``) with every input
    stats_width: int = 0
    n_stats: int = N_STATS
    # optional extra channels for the statistics encoder (warm-started by named part in load_compatible):
    # campbell_features: event-amplitude proxy asinh(r3 / sqrt(r2^2 + d^2)) and skewness-gated mean-activity
    # fraction asinh((sqrt(var_ph)/M) * r2^2 * r3 / (r3^2 + d^2)), separating small dense from large sparse events
    campbell_features: bool = False
    # count_features: log(n_fast / 1000), log(n_blocks / 16) and their validity flags
    count_features: bool = False
    # svd_features: length-normalised shared-mode variance share and 3 spatial weights, plus validity flag
    svd_features: bool = False
    # every branch also reads the movie's deviation from the mean image as a fraction of it and in photon-noise
    # units (``normalised_channels``); the first layers' new columns start at 0 when a checkpoint is loaded
    norm_channels: bool = False
    # weighted same-frame pooling: this many weightings of the surround, each from the statistics encoder's
    # context (box model with stats_width > 0); 0 = none
    pool_weights: int = 0
    # the same-frame estimate of every frame as input of the past and future branches (box model): the pooled
    # deviation at arm_scales (half-widths, 0 = the whole window), unweighted and with each weighting
    pool_to_arms: bool = False
    arm_scales: list[int] = field(default_factory=lambda: [16, 0])
    # zero all 5 make_inputs channels on invalid/missing frames (x * x[:, 1:2]) before feeding CausalBranch and
    # HalfPlaneBranch, preventing non-zero static maps (mi, vf, vr) on missing frames from biasing trial edges
    mask_branch_inputs: bool = False
    # modulate HalfPlaneBranch's pointwise input projection before its first 2x3 spatial conv so active surround
    # pixels can be gated before spatial mixing (needs box model and stats_width > 0)
    hp_mod_in: bool = False
    # analytical inverse-excess surround pooling weight 1 / (1 + max(fast_rel, 0) + max(fast_skew_rel, 0)) so
    # active surround synapses are downweighted from step 0 during synchronous barrages (box + stats_width > 0)
    quiet_pool_weight: bool = False
    # pass 3D per-frame varfac (frame, row, col) into make_inputs instead of the trial-mean 2D varfac
    frame_varfac: bool = False
    # pass 2 frame-level subpixel bilinear blur channels [4*fr*(1-fr), 4*fc*(1-fc)] into fusion
    subpixel_features: bool = False
    # session-level statistics maps (S9 plan 3a; ``sessionmaps``): the statistics encoder also reads the same
    # features made from the session's maps (``sess_<map>``: frame-weighted means over the session's trials of the
    # path, counts summed); a part of its input of its own, whose weights start at 0 when a checkpoint without it
    # is loaded, so the warm start is exact
    session_maps: bool = False
    # the past and future branches on the means of blocks of ``arm_rate`` frames, their outputs interpolated
    # (``lowrate``); the parts that see the current frame, the fusion and the outputs stay at the full rate.
    # ``temporal_dilations`` then count blocks
    arm_rate: int = 1
    # the changes that the whole field shares (``sharedchange``, ``shared_features``): inputs of the fusion, and terms
    # of the baseline's correction with a gate each (``head_edge``'s pattern; the gates start at SHARED_START)
    shared_change: bool = False
    # "modes": the other trials' three modes beside brightness and shift; "depth": the pixels' response to depth
    # (``depthimage``) in their place, and the field's brightness as slow changes only (``sharedchange.SLOW_FRAMES``)
    shared_images: str = "modes"
    # the changes that the field shares are fitted before the network and taken out (``fieldfit``): the network reads
    # the movie divided by the fit, its outputs are multiplied by it, and the fit's two parts (motion, slow brightness)
    # at the output voxels are inputs of the fusion and terms of the correction with a gate each, which start at 0.
    # Nothing then needs to see the output frame: without ``box_radius`` the blind spot is the slab
    field_fit: bool = False
    # the slow variance and the shared modes of the statistics encoder from the recording's other trials
    # (``othertrials``) instead of the trial's own, which hold the noise of the frames to predict
    others_maps: bool = False

    def __post_init__(self):
        if self.shared_images not in SHARED_IMAGES:
            raise ValueError(f"shared_images must be one of {', '.join(SHARED_IMAGES)}, not {self.shared_images!r}")
        if self.field_fit and self.shared_change:
            raise ValueError("field_fit takes the changes that the field shares out before the network; shared_change "
                             "would fit them again to what is left")
        if self.field_fit and self.box_radius >= 0:
            raise ValueError("field_fit has the slab as its blind spot (box_radius -1): the half-plane branches and the "
                             "pooled inputs of the output frame would show the network the activity of the frames to predict")
        if self.others_maps and self.session_maps:
            raise ValueError("others_maps leaves the trial's own noise out of the slow variance and the shared modes; "
                             "session_maps would bring it back: the session's means hold the trial itself")

    def stats_input_parts(self) -> list[tuple[str, int]]:
        """Input parts of ``StatsEncoder.inp`` in channel order: ``(name, count)``; the session parts
        (``session_<group>``) are the trial groups' channels made from the session maps."""
        trial = [("base", self.n_stats),
                 ("campbell", 2 if self.campbell_features else 0),
                 ("counts", 4 if self.count_features else 0),
                 ("svd", 5 if self.svd_features else 0)]
        # the session's features in the same groups, each a part of its own (a group added later warm-starts too)
        return trial + [(f"session_{name}", n if self.session_maps else 0) for name, n in trial]

    @property
    def stats_inputs(self) -> int:
        """Total input channels of ``StatsEncoder``."""
        return sum(n for _, n in self.stats_input_parts())

    def needed_maps(self) -> tuple[str, ...]:
        """Trial map names required from ``regstats`` / ``trialmaps`` when ``stats_width > 0``; with
        ``session_maps`` also the session's (``sess_<map>`` and ``sess_mean``)."""
        base = MAPS + (COUNT_MAPS if self.count_features else ()) + (SVD_MAPS if self.svd_features else ())
        trial = tuple(self.map_of(k) for k in base)
        if not self.session_maps:
            return trial
        return trial + tuple(f"sess_{k}" for k in base) + ("sess_mean",)

    @property
    def reads_maps(self) -> bool:
        """Whether prediction needs the trial's statistics file (``input_maps``)."""
        return bool(self.stats_width or self.shared_change or self.field_fit)

    def input_maps(self) -> tuple[str, ...]:
        """The maps of a trial that prediction reads: the encoder's (``needed_maps``) and those of the fit of the
        changes that the field shares (``sharedchange.maps_of``, ``fieldfit.MAPS``)."""
        return tuple(dict.fromkeys(self.needed_maps() + (shared_maps_of(self.shared_images) if self.shared_change else ())
                                   + (FIT_MAPS if self.field_fit else ())))

    def map_of(self, name: str) -> str:
        """The map that the statistics encoder reads as ``name``: with ``others_maps`` the other trials' for the slow
        variance and the shared modes."""
        return f"others_{name}" if self.others_maps and (name == "slow_rel" or name in SVD_MAPS) else name

    @property
    def n_pool_weighted(self) -> int:
        return self.n_pool * self.pool_weights

    @property
    def n_pool_quiet(self) -> int:
        return self.n_pool if self.quiet_pool_weight else 0

    @property
    def n_arm_pool(self) -> int:
        """Pooled same-frame channels of the past and future branches."""
        if not self.pool_to_arms:
            return 0
        return (1 + self.pool_weights + (1 if self.quiet_pool_weight else 0)) * len(self.arm_scales)

    @property
    def branch_inputs(self) -> int:
        """Input channels of the half-plane branches' first layers; the past
        and future branches have ``n_arm_pool`` more."""
        return self.n_inputs + (2 if self.norm_channels else 0)

    def branch_input_parts(self, temporal: bool) -> list[tuple[str, int]]:
        """The input channels of a branch's first layer, in order: (name,
        count), counts of 0 for parts the model does not have; ``temporal``:
        the past and future branches (else a half-plane branch).
        ``train.load_compatible`` matches a checkpoint's columns to a model
        with more parts by these names, so an option added later does not
        shift the columns of one the checkpoint already has."""
        n = len(self.arm_scales) if self.pool_to_arms and temporal else 0
        return [("inputs", self.n_inputs), ("normalised", 2 if self.norm_channels else 0),
                ("pooled", n), ("pooled_weighted", n * self.pool_weights),
                ("pooled_quiet", n if self.quiet_pool_weight else 0)]

    @property
    def spatial_factor(self) -> int:
        """Spatial downsampling actually used (none for the own-trace model)."""
        return 1 if self.spatial_kernel == 1 else max(1, self.downsample)

    @property
    def temporal_reach(self) -> int:
        """Frames (blocks, with ``arm_rate``) of context of the past and future branches beyond the blind spot."""
        return 2 * sum(self.temporal_dilations)

    @property
    def window_frames(self) -> int:
        """Frames of context that a window needs on each side of its output frames."""
        blocks = self.arm_gap + 1 + self.temporal_reach
        blocks = blocks if self.arm_rate <= 1 else self.arm_rate * (blocks + 1)  # + 1: the interpolation's other block
        # the shared changes over 8 frames take the 4 after the output frame; a multiple of arm_rate, as the tiles start
        return blocks if not self.shared_change else max(blocks, 4 + -4 % max(self.arm_rate, 1))

    @property
    def arm_gap(self) -> int:
        """Blocks hidden from the past and future branches on each side: at least ``gap`` frames at every output."""
        return self.gap if self.arm_rate <= 1 else lowrate.hidden_blocks(self.gap, self.arm_rate)

    @property
    def box(self) -> bool:
        return self.box_radius >= 0

    @property
    def hp_temporal_reach(self) -> int:
        """Frames of context on each side of the half-plane branches."""
        return sum(self.hp_temporal_dilations)

    @property
    def hp_reach(self) -> int:
        """Pixels from an output to the furthest input of a half-plane branch
        (towards its half-plane; the other axis reaches less)."""
        d = self.hp_spatial_dilations
        nf = min(self.hp_full_res_blocks, len(d))
        low = d[nf:]
        return self.box_radius + 1 + sum(d[:nf]) + 2 * sum(low) + (1 if low else 0)

    @property
    def spatial_reach(self) -> int:
        """Pixels of context on each side (an upper bound) that a window must
        carry around its output region; the pooled features use whatever the
        window holds. With the statistics encoder the features that a branch
        mixes over its reach are modulated by contexts that read the maps
        ``STATS_REACH`` px further, so ``stats_halo`` is added: an output then
        does not depend on the window's border."""
        if self.spatial_kernel == 1:
            reach = 0
        else:
            k = self.spatial_kernel // 2
            s = self.spatial_dilations
            reach = 0
            for i in range(len(self.temporal_dilations)):
                reach += k * s[min(i, len(s) - 1)] * (1 if i < self.full_res_blocks else self.spatial_factor)
            reach += self.spatial_factor - 1
        reach = max(reach, self.hp_reach) if self.box else reach
        return reach + self.stats_halo

    @property
    def stats_halo(self) -> int:
        """Pixels that the statistics encoder adds to the halo: its reach,
        rounded up to a multiple of the branches' downsampling (the slab
        branches' ``spatial_factor``, the half-plane branches' 2). The
        half-resolution cells start at the window's corner, so only a halo
        that grows by whole cells leaves them on the same pixels: a
        checkpoint without the encoder then gives the same outputs in the
        wider window. 0 without the encoder."""
        if not self.stats_width:
            return 0
        cell = math.lcm(self.spatial_factor, 2 if self.box else 1)
        return -(-STATS_REACH // cell) * cell

    @property
    def n_pool(self) -> int:
        return 2 * len(self.pool_scales) if self.box else 0

    @property
    def n_motion(self) -> int:
        return 2 * len(self.pool_scales) + 4 if self.box and self.motion_features else 0

    @property
    def n_edge(self) -> int:
        return N_EDGE if self.edge_features else 0

    @property
    def n_subpixel(self) -> int:
        return 2 if self.subpixel_features else 0

    @property
    def n_shared(self) -> int:
        return N_SHARED if self.shared_change else 0

    @property
    def n_fit(self) -> int:
        return len(FIT_FIELDS) if self.field_fit else 0

    def fusion_inputs(self) -> list[tuple[str, int]]:
        """The first fusion layer's input channels, in order: (name, count),
        counts of 0 for parts the model does not have. ``train.load_compatible``
        matches a checkpoint's fusion columns to a grown model by these names."""
        box = self.box
        return [("past", self.width), ("future", self.width), ("window", N_FEATS),
                ("half_planes", 4 * self.hp_width if box else 0), ("pooled", self.n_pool),
                ("motion", self.n_motion), ("edge", self.n_edge), ("stats", self.stats_width),
                ("pooled_weighted", self.n_pool_weighted), ("pooled_quiet", self.n_pool_quiet),
                ("subpixel", self.n_subpixel), ("shared", self.n_shared), ("fit", self.n_fit)]


def _residual(x: torch.Tensor, alpha: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """x + alpha * h; in place in inference when the dtypes agree (a model
    cast to half precision), which saves a full-size temporary per block."""
    if not torch.is_grad_enabled() and x.dtype == h.dtype == alpha.dtype:
        return x.add_(h.mul_(alpha))
    return x + alpha * h


class PointwiseBlock(nn.Module):
    """x + alpha * W2(GELU(W1 x)), all 1x1x1: nonlinear processing at each
    voxel without reach. alpha starts at 0 (ReZero), so the block starts as
    the identity."""

    def __init__(self, width: int, hidden: int, init: str = "rezero"):
        super().__init__()
        if init not in ("rezero", "zero_out"):
            raise ValueError(f"pointwise_init must be rezero or zero_out, not {init!r}")
        self.w1 = nn.Conv3d(width, hidden, 1)
        self.w2 = nn.Conv3d(hidden, width, 1)
        self.alpha = nn.Parameter(torch.zeros(1) if init == "rezero" else torch.ones(1))
        if init == "zero_out":
            nn.init.zeros_(self.w2.weight)
            nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _residual(x, self.alpha, self.w2(F.gelu(self.w1(x))))


def _pointwise(width: int, cfg: "ModelConfig", n: int) -> nn.ModuleList:
    return nn.ModuleList([PointwiseBlock(width, cfg.mlp_hidden * width, cfg.pointwise_init) for _ in range(n)])


class StatsEncoder(nn.Module):
    """The context of each pixel from the trial's maps: (B, n, H, W) ->
    (B, width, H, W). ``STATS_REACH`` 3 x 3 layers at full resolution,
    residual after the first, so a context reads the maps within
    ``STATS_REACH`` px. A wider encoder would widen every window's halo by
    as much (``ModelConfig.spatial_reach``), and the branches spread the
    modulated features over their own reach anyway. Zero padding at the
    window's border, which the halo keeps away from the outputs."""

    def __init__(self, n_in: int, width: int):
        super().__init__()
        self.inp = nn.Conv2d(n_in, width, 3, padding=1)
        self.full = nn.ModuleList([nn.Conv2d(width, width, 3, padding=1) for _ in range(STATS_REACH - 1)])

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.inp(s))
        for conv in self.full:
            h = h + F.gelu(conv(h))
        return h


class Modulation(nn.Module):
    """``h * (1 + gamma) + beta`` after each of ``n`` blocks, gamma and beta
    (per channel and pixel, constant in time) from a 1 x 1 layer on the
    context. The layers start at zero: the identity."""

    def __init__(self, ctx_width: int, width: int, n: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(ctx_width, 2 * width, 1) for _ in range(n)])
        for layer in self.layers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, i: int, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:  # h (B, C, T, H, W)
        gamma, beta = self.layers[i](ctx).to(h.dtype).unsqueeze(2).chunk(2, 1)
        if not torch.is_grad_enabled():
            return h.mul_(1 + gamma).add_(beta)
        return h * (1 + gamma) + beta


def _pooled_ctx(ctx: torch.Tensor, f: int) -> torch.Tensor:
    """The context on a grid coarser by ``f`` (the mean of each f x f block,
    the border padded with zeros as the features are)."""
    if f == 1:
        return ctx
    H, W = ctx.shape[2:]
    return F.avg_pool2d(F.pad(ctx, (0, (-W) % f, 0, (-H) % f)), f)


def _run_block(cfg: "ModelConfig", training: bool, block: nn.Module, h: torch.Tensor, mod=None, i: int = 0,
               ctx=None) -> torch.Tensor:
    """One block of a branch, then its modulation (if any); recomputed in the
    backward pass instead of stored when checkpointing."""
    if mod is None or ctx is None:
        if cfg.checkpoint and training and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
        return block(h)
    if cfg.checkpoint and training and (h.requires_grad or ctx.requires_grad):
        both = lambda a, c: mod(i, block(a), c)  # noqa: E731
        return torch.utils.checkpoint.checkpoint(both, h, ctx, use_reentrant=False)
    return mod(i, block(h), ctx)


class CausalBlock(nn.Module):
    """Per-frame spatial conv, then a causal dilated temporal conv, residual.

    The residual branch is scaled by a learnable factor that starts at 0
    (ReZero), which keeps deep stacks stable without a normalization layer.
    Normalizations that pool over frames (GroupNorm, BatchNorm) would leak
    hidden frames into the output, and a per-position channel norm costs
    several full-size temporaries per block."""

    def __init__(self, width: int, t_dil: int, s_dil: int, s_kernel: int, mlp: nn.ModuleList | None = None):
        super().__init__()
        self.mlp = mlp if mlp is not None and len(mlp) else None  # pointwise blocks after this one (branch_mlp)
        self.t_pad = 2 * t_dil  # kernel 3 in time
        if s_kernel > 1:
            pad = (s_kernel // 2) * s_dil
            self.spatial = nn.Conv3d(width, width, (1, s_kernel, s_kernel), padding=(0, pad, pad), dilation=(1, s_dil, s_dil))
        else:
            self.spatial = nn.Conv3d(width, width, 1)
        self.temporal = nn.Conv3d(width, width, (3, 1, 1), dilation=(t_dil, 1, 1))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T, H, W)
        h = F.gelu(self.spatial(x))
        # past-only padding: padding both sides and keeping the first T outputs
        # is the same and saves a padded copy of h
        h = F.conv3d(h, self.temporal.weight, self.temporal.bias, padding=(self.t_pad, 0, 0),
                     dilation=self.temporal.dilation)[:, :, : x.shape[2]]
        out = _residual(x, self.alpha, F.gelu(h))
        for b in self.mlp or ():
            out = b(out)
        return out


class CausalBranch(nn.Module):
    """Output at t depends on inputs at frames <= t - shift only.

    The first ``full_res_blocks`` blocks run at full resolution; the rest run
    on a per-frame strided downsampling and are upsampled (nearest, per frame)
    and added back. Every spatial operation acts within a frame, so causality
    in time is kept exactly."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        w, s_dils, f = cfg.width, cfg.spatial_dilations, cfg.spatial_factor
        self.inp = nn.Conv3d(cfg.branch_inputs + cfg.n_arm_pool, w, 1)
        blocks = [CausalBlock(w, d, s_dils[min(i, len(s_dils) - 1)], cfg.spatial_kernel,
                              _pointwise(w, cfg, cfg.branch_mlp))
                  for i, d in enumerate(cfg.temporal_dilations)]
        n_full = len(blocks) if f == 1 else min(cfg.full_res_blocks, len(blocks))
        self.full = nn.ModuleList(blocks[:n_full])
        self.low = nn.ModuleList(blocks[n_full:])
        self.down = nn.Conv3d(w, w, (1, f, f), stride=(1, f, f)) if len(self.low) else None
        self.shift = cfg.arm_gap + 1
        self.mod = Modulation(cfg.stats_width, w, len(blocks)) if cfg.stats_width else None

    def _run(self, block: nn.Module, h: torch.Tensor, i: int = 0, ctx=None) -> torch.Tensor:
        return _run_block(self.cfg, self.training, block, h, self.mod, i, ctx)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(x)
        for i, b in enumerate(self.full):
            h = self._run(b, h, i, ctx)
        if self.down is not None:
            T, H, W = h.shape[2:]
            f = self.cfg.spatial_factor
            hp = F.pad(h, (0, (-W) % f, 0, (-H) % f))
            low = self.down(hp)
            ctx_low = None if ctx is None else _pooled_ctx(ctx, f)
            for i, b in enumerate(self.low, len(self.full)):
                low = self._run(b, low, i, ctx_low)
            up = F.interpolate(low, size=(T, hp.shape[3], hp.shape[4]), mode="nearest")
            h = h + up[..., :H, :W]
        # shift forward in time: out[t] = h[t - shift]
        h = F.pad(h, (0, 0, 0, 0, self.shift, 0))[:, :, : x.shape[2]]
        return h


class HalfPlaneBlock(nn.Module):
    """Spatial conv that sees rows r - dil and r only (kernel 2 x 3, top
    padding; columns symmetric), then a symmetric dilated temporal conv,
    residual with a ReZero scale."""

    def __init__(self, width: int, t_dil: int, s_dil: int, mlp: nn.ModuleList | None = None):
        super().__init__()
        self.mlp = mlp if mlp is not None and len(mlp) else None  # pointwise blocks after this one (branch_mlp)
        self.t_dil, self.s_dil = t_dil, s_dil
        self.spatial = nn.Conv3d(width, width, (1, 2, 3), dilation=(1, s_dil, s_dil))
        self.temporal = nn.Conv3d(width, width, (3, 1, 1), dilation=(t_dil, 1, 1))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T, H, W)
        d = self.s_dil
        # cols d | d, rows d on top only: padding rows on both sides and keeping
        # the first H outputs is the same and saves a padded copy of x
        h = F.conv3d(x, self.spatial.weight, self.spatial.bias, padding=(0, d, d),
                     dilation=self.spatial.dilation)[:, :, :, : x.shape[3]]
        h = F.conv3d(F.gelu(h), self.temporal.weight, self.temporal.bias, padding=(self.t_dil, 0, 0),
                     dilation=self.temporal.dilation)
        out = _residual(x, self.alpha, F.gelu(h))
        for b in self.mlp or ():
            out = b(out)
        return out


class HalfPlaneBranch(nn.Module):
    """Output at row r depends on inputs at rows <= r - (box_radius + 1) only,
    any column, frames within the temporal reach.

    Half resolution keeps the half-plane exact: a strided 2 x 2 conv makes low
    row i from rows 2i and 2i + 1; after the low blocks (which see low rows
    <= i), nearest upsampling and a one-row shift give full row r the low row
    (r - 1) // 2, which saw rows <= r only. The input height must be even."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.hp_width
        self.inp = nn.Conv3d(cfg.branch_inputs, w, 1)
        blocks = [HalfPlaneBlock(w, td, sd, _pointwise(w, cfg, cfg.branch_mlp))
                  for td, sd in zip(cfg.hp_temporal_dilations, cfg.hp_spatial_dilations)]
        nf = min(cfg.hp_full_res_blocks, len(blocks))
        self.full = nn.ModuleList(blocks[:nf])
        self.low = nn.ModuleList(blocks[nf:])
        self.down = nn.Conv3d(w, w, (1, 2, 2), stride=(1, 2, 2)) if len(self.low) else None
        self.shift = cfg.box_radius + 1
        self.mod_in = Modulation(cfg.stats_width, w, 1) if cfg.stats_width and cfg.hp_mod_in else None
        self.mod = Modulation(cfg.stats_width, w, len(blocks)) if cfg.stats_width else None

    def _run(self, block: nn.Module, h: torch.Tensor, i: int = 0, ctx=None) -> torch.Tensor:
        return _run_block(self.cfg, self.training, block, h, self.mod, i, ctx)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        H, W = x.shape[3:]
        h = self.inp(x)
        if self.mod_in is not None and ctx is not None:
            h = self.mod_in(0, h, ctx)
        for i, b in enumerate(self.full):
            h = self._run(b, h, i, ctx)
        if self.down is not None:
            low = self.down(h)
            ctx_low = None if ctx is None else _pooled_ctx(ctx, 2)
            for i, b in enumerate(self.low, len(self.full)):
                low = self._run(b, low, i, ctx_low)
            up = F.interpolate(low, size=h.shape[2:], mode="nearest")
            h = h + F.pad(up, (0, 0, 1, 0))[..., :H, :]  # row r <- low row (r - 1) // 2
        return F.pad(h, (0, 0, self.shift, 0))[..., :H, :]  # out[r] = h[r - shift]


def _box_sums(a: torch.Tensor, half: int) -> torch.Tensor:
    """Sums of a (N, H, W) over squares of half-width `half` around every
    pixel (clipped at the edges), from an integral image."""
    N, H, W = a.shape
    I = F.pad(a.cumsum(1).cumsum(2), (1, 0, 1, 0))
    r = torch.arange(H, device=a.device)
    c = torch.arange(W, device=a.device)
    r0, r1 = (r - half).clamp(0, H), (r + half + 1).clamp(0, H)
    c0, c1 = (c - half).clamp(0, W), (c + half + 1).clamp(0, W)
    return I[:, r1][:, :, c1] - I[:, r0][:, :, c1] - I[:, r1][:, :, c0] + I[:, r0][:, :, c0]


def pooled_features(x: torch.Tensor, t0: int, t1: int, radius: int, scales: list[int],
                    weights: torch.Tensor | None = None) -> torch.Tensor:
    """Same-frame fractional deviation of the movie from the mean image over
    squares around each pixel minus its box (|dr|, |dc| <= radius), for frames
    t0..t1-1: (B, 2 * len(scales), t1 - t0, H, W), the single frame and the
    mean of frames t-3..t+4, each clamped to +-1. x as from ``make_inputs``.
    With ``weights`` (B, K, H, W), positive and constant in time, every
    surround pixel counts with its weight, sum(w (movie - mean image)) /
    sum(w mean image), once per weighting: (B, K * 2 * len(scales), t1 - t0,
    H, W), the weightings one after the other."""
    B0, _, T, H, W = x.shape
    a, b = max(0, t0 - 3), min(T, t1 + 4)
    m, v, mi = x[:, 0, a:b].float(), x[:, 1, a:b].float(), x[:, 2, a:b].float()
    num, den = v * (m - mi), v * mi.clamp_min(0)
    K = 1
    if weights is not None:
        K = weights.shape[1]
        w = weights.float()[:, :, None]  # (B, K, 1, H, W)
        num, den = num[:, None] * w, den[:, None] * w
    B = B0 * K
    num, den = num.reshape(-1, H, W), den.reshape(-1, H, W)
    bn, bd = _box_sums(num, radius), _box_sums(den, radius)
    out = []
    for s in scales:
        half = s if s > 0 else max(H, W)
        sn = (_box_sums(num, half) - bn).view(B, b - a, H, W)
        sd = (_box_sums(den, half) - bd).view(B, b - a, H, W)
        r1 = torch.where(sd > 1e-6, sn / sd.clamp_min(1e-6), torch.zeros_like(sn))
        cn = F.pad(sn.cumsum(1), (0, 0, 0, 0, 1, 0))
        cd = F.pad(sd.cumsum(1), (0, 0, 0, 0, 1, 0))
        t = torch.arange(t0, t1, device=x.device)
        lo, hi = (t - 3).clamp(a, b) - a, (t + 5).clamp(a, b) - a
        n8, d8 = cn[:, hi] - cn[:, lo], cd[:, hi] - cd[:, lo]
        r8 = torch.where(d8 > 1e-6, n8 / d8.clamp_min(1e-6), torch.zeros_like(n8))
        out += [r1[:, t0 - a: t1 - a].clamp(-1, 1), r8.clamp(-1, 1)]
    return torch.stack(out, 1).reshape(B0, K * len(out), t1 - t0, H, W)


def pooled_frames(x: torch.Tensor, radius: int, scales: list[int], weights: torch.Tensor | None = None,
                  chunk: int = 128) -> torch.Tensor:
    """The single-frame pooled deviation of ``pooled_features`` for every
    frame of the window: (B, (1 + K) * len(scales), T, H, W), the unweighted
    one first, then the K weightings of ``weights`` (B, K, H, W), each at
    every scale; clamped to +-1, 0 where the surround has no data. Frames
    are done ``chunk`` at a time (memory)."""
    B, _, T, H, W = x.shape
    w = None
    if weights is not None:
        w = torch.cat([torch.ones_like(weights[:, :1]), weights], 1).float()[:, :, None]  # (B, 1 + K, 1, H, W)
    out = []
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        m, v, mi = x[:, 0, a:b].float(), x[:, 1, a:b].float(), x[:, 2, a:b].float()
        num, den = (v * (m - mi))[:, None], (v * mi.clamp_min(0))[:, None]  # (B, 1, frames, H, W)
        if w is not None:
            num, den = num * w, den * w
        n = num.shape[1]
        num, den = num.reshape(-1, H, W), den.reshape(-1, H, W)
        bn, bd = _box_sums(num, radius), _box_sums(den, radius)
        parts = []
        for sc in scales:
            half = sc if sc > 0 else max(H, W)
            sn, sd = _box_sums(num, half) - bn, _box_sums(den, half) - bd
            r = torch.where(sd > 1e-6, sn / sd.clamp_min(1e-6), torch.zeros_like(sn)).clamp(-1, 1)
            parts.append(r.view(B, n, b - a, H, W))
        out.append(torch.stack(parts, 2).reshape(B, n * len(scales), b - a, H, W))
    return torch.cat(out, 2)


def shared_solution(rhs: torch.Tensor, gram: torch.Tensor, gram0: torch.Tensor, own_rhs: torch.Tensor,
                    own_gram: torch.Tensor, basis: torch.Tensor, mi: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """The field's shared changes at flat pixels, without what the pixels' own boxes hold (``shared_features``).

    rhs (B, T + 7, K) and gram (B, T + 7, K, K): the field's sums (``sharedchange.SharedField``) for the output frames
    t0..t1-1 and the 3 before and 4 after them (0: no data); gram0 (B, K, K): over all pixels; own_rhs (B, K, T + 7, P)
    and own_gram (B, K, K, P): each pixel's box's part of them, own_gram for a frame with data; basis (B, K, P), mi and
    n (B, P): the images, the mean image and the other trials' count at the pixels. Returns (B, N_SHARED, T, P)."""
    B, K, _, P = own_rhs.shape
    T = rhs.shape[1] - 7
    eye = torch.eye(K, device=rhs.device, dtype=torch.float64) * SHARED_RIDGE
    seen = (gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0).to(rhs.dtype)  # (B, T + 7): frames with data
    own_rhs = own_rhs * seen[:, None, :, None]  # a frame without the field's sums (another trial's, say) gives nothing
    lit = mi > 0
    per = basis / mi.clamp_min(1e-3)[:, None]  # the images as fractions of the mean image
    groups = [slice(a, b) for a, b in SHARED_GROUPS]
    out = []
    for w in SHARED_WIDTHS:
        lo, hi = (3, 4) if w == 1 else (0, 8)  # frames t, or t-3..t+4, of the padded ones

        def over(a, dim):  # sums over the w frames of each output frame
            if w == 1:
                return a.narrow(dim, lo, T)
            c = torch.cat([torch.zeros_like(a.narrow(dim, 0, 1)), a.cumsum(dim)], dim)
            return c.narrow(dim, hi, T) - c.narrow(dim, 0, T)
        inv = torch.linalg.inv(over(gram.double(), 1) + eye).to(rhs.dtype)  # (B, T, K, K)
        r = over(rhs, 1).permute(0, 2, 1)[..., None] - over(own_rhs, 2)  # (B, K, T, P)
        c0 = torch.einsum("btjk,bktp->bjtp", inv, r)
        # the box also leaves the matrix: to first order, as it holds a small part of the field
        fix = torch.einsum("bjkp,bktp->bjtp", own_gram, c0) * over(seen, 1)[:, None, :, None]
        c = c0 + torch.einsum("btjk,bktp->bjtp", inv, fix)
        out += [torch.where(lit[:, None], (per[:, g, None] * c[:, g]).sum(1).clamp(-1, 1), c.new_zeros(())) for g in groups]
    inv0 = torch.linalg.inv(gram0.double() + eye).to(rhs.dtype)
    for g in groups:  # the photon noise of a frame's estimate at the pixel, as a power of ten
        sd = torch.einsum("bjp,bjk,bkp->bp", per[:, g], inv0[:, g, g], per[:, g]).clamp_min(0).sqrt()
        out.append(torch.where(lit, torch.log10(sd.clamp_min(1e-4)).clamp(-4, 0) + 2, 0.0)[:, None].expand(-1, T, -1))
    out += [torch.log1p(n.clamp_min(0))[:, None].expand(-1, T, -1) / 2, (n >= 0.5).to(rhs.dtype)[:, None].expand(-1, T, -1)]
    return torch.stack(out, 1)


def with_slow(feats: torch.Tensor, slow: torch.Tensor, lit: torch.Tensor) -> torch.Tensor:
    """``shared_solution``'s output (B, N_SHARED, T, ...) with the field's slow brightness (B, T, 2) in place of the
    brightness of the frame and of 8 frames, at the pixels ``lit`` (B, ...)."""
    s = slow.to(feats.dtype).clamp(-1, 1)
    s = s.view(s.shape[:2] + (2,) + (1,) * (feats.dim() - 3)) * lit[:, None, None].to(feats.dtype)  # (B, T, 2, ...)
    out = feats.clone()
    out[:, 0], out[:, len(SHARED_GROUPS)] = s[:, :, 0], s[:, :, 1]
    return out


def shared_features(x: torch.Tensor, shared: dict, t0: int, t1: int, radius: int, rows: slice, cols: slice,
                    images: str = "modes") -> torch.Tensor:
    """The changes that the whole field shares (``sharedchange``) at the pixels ``rows`` x ``cols`` of a window and its
    frames t0..t1-1: (B, N_SHARED, t1 - t0, H', W'). For the frame and for the frames t-3..t+4, the brightness change, the
    change along the recording's modes and that of a shift and a change of focus, each as a fraction of the pixel's mean
    image (clamped to +-1); then the photon noise of the three (log10, constant in time), how many other trials the modes
    come from (log1p / 2) and whether there is any. With ``images`` "depth": the pixels' response to depth in place of
    the modes, the brightness averaged over 0.5 and 2 s in place of the frame's and the 8 frames'
    (``sharedchange.SharedField.slow``), and 1 plus the number of trials that the response was learned from.

    x as from ``make_inputs``; ``shared``: the window's fields (``sharedchange.FIELDS`` without the prefix). The sums over
    the field hold the pixel's own box (|dr|, |dc| <= radius); its part is made from the window's movie in the same way
    and subtracted, so the output does not depend on the frame's values in the box. Computed in float32 outside
    autocast."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        B, _, T, H, W = x.shape
        r0, r1, _ = rows.indices(H)
        c0, c1, _ = cols.indices(W)
        i0, i1, j0, j1 = max(r0 - radius, 0), min(r1 + radius, H), max(c0 - radius, 0), min(c1 + radius, W)
        a, b = t0 - 3, t1 + 4
        f = [shared[k].float() for k in ("rhs", "gram", "basis", "weight", "n", "gram0")]
        rhs, gram, basis, weight, n, gram0 = f
        pad = (max(0, -a), max(0, b - T))
        ts = slice(max(a, 0), min(b, T))
        rhs = F.pad(rhs[:, ts], (0, 0) + pad)
        gram = F.pad(gram[:, ts], (0, 0, 0, 0) + pad)
        m, v, mi = (x[:, q, ts, i0:i1, j0:j1].float() for q in range(3))
        near, wt = basis[:, :, i0:i1, j0:j1], weight[:, None, i0:i1, j0:j1]
        K, h, w = near.shape[1], i1 - i0, j1 - j0
        cut = (Ellipsis, slice(r0 - i0, r1 - i0), slice(c0 - j0, c1 - j0))
        d = (v * (m - mi))[:, None]
        own = torch.cat([_box_sums(((wt * near)[:, k, None, None] * d).reshape(-1, h, w), radius)[cut].reshape(B, 1, -1, (r1 - r0) * (c1 - c0))
                         for k in range(K)], 1)  # (B, K, frames, pixels)
        own = F.pad(own, (0, 0) + pad)
        pairs = _box_sums((wt[:, :, None] * near[:, :, None] * near[:, None]).reshape(-1, h, w), radius)[cut]
        out = shared_solution(rhs, gram, gram0, own, pairs.reshape(B, K, K, -1), basis[:, :, r0:r1, c0:c1].flatten(2),
                              x[:, 2, 0, r0:r1, c0:c1].float().flatten(1), n[:, r0:r1, c0:c1].flatten(1))
        if images == "depth":
            slow = F.pad(shared["slow"][:, max(t0, 0):min(t1, T)].float(), (0, 0, max(0, -t0), max(0, t1 - T)))
            out = with_slow(out, slow, x[:, 2, 0, r0:r1, c0:c1].flatten(1) > 0)
        return out.reshape(B, N_SHARED, t1 - t0, r1 - r0, c1 - c0)


def shared_correction(gates: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
    """What the shared changes add to the baseline's log correction: the sum of the gates (B, 6, ...) times the changes
    (the first 6 channels of ``shared_features``)."""
    return (gates.float() * feats[:, :gates.shape[1]].float()).sum(1)


def mean_image_derivs(mi: torch.Tensor) -> torch.Tensor:
    """d/drow, d/dcol, d2/drow2, d2/dcol2 of the mean image (B, H, W) by
    central differences: (B, 4, H, W), 0 where a neighbour is not imaged
    (mean image 0) and at the window's edge."""
    ok = mi > 0
    z = torch.zeros_like(mi)
    up, dn = F.pad(mi[:, :-1], (0, 0, 1, 0)), F.pad(mi[:, 1:], (0, 0, 0, 1))  # mi[r-1], mi[r+1]
    lf, rt = F.pad(mi[:, :, :-1], (1, 0)), F.pad(mi[:, :, 1:], (0, 1))  # mi[c-1], mi[c+1]
    okr = ok & (up > 0) & (dn > 0)
    okc = ok & (lf > 0) & (rt > 0)
    return torch.stack([torch.where(okr, (dn - up) / 2, z), torch.where(okc, (rt - lf) / 2, z),
                        torch.where(okr, dn - 2 * mi + up, z), torch.where(okc, rt - 2 * mi + lf, z)], 1)


def motion_features(x: torch.Tensor, t0: int, t1: int, radius: int, scales: list[int],
                    ridge: float = 0.05) -> torch.Tensor:
    """Local displacement and blur seen in the surround, as the change they make
    at the pixel. Over the same squares minus the box as ``pooled_features``,
    each frame's deviation from the mean image M is fitted by weighted least
    squares (weights 1 / M, photon noise) as a M + th_1 dM/drow + th_2 dM/dcol +
    th_3 d2M/drow2 + th_4 d2M/dcol2 (th_1,2 = -displacement, th_3,4 = blur);
    the feature is (th_1 dM/drow + ... + th_4 d2M/dcol2) / M at the pixel itself,
    for the frame and for the mean of frames t-3..t+4, clamped to +-1. A shift
    brightens one side of a structure and darkens the other, which the
    fractional deviations of ``pooled_features`` average away; this keeps it.
    Also returned (last 4 channels): the pixel's own dM/drow / M, dM/dcol / M,
    d2M/drow2 / M, d2M/dcol2 / M (clamped to +-1), constant in time. Output
    (B, 2 * len(scales) + 4, t1 - t0, H, W); x as from ``make_inputs``. The
    mean image is a whole-trial map, so the derivatives leak nothing; the
    movie enters only outside the box. Computed in float32 (outside autocast:
    the small solves need the precision)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _motion_features(x.float(), t0, t1, radius, scales, ridge)


def _motion_features(x, t0, t1, radius, scales, ridge):
    B, _, T, H, W = x.shape
    a, b = max(0, t0 - 3), min(T, t1 + 4)
    m, v = x[:, 0, a:b], x[:, 1, a:b]
    mi = x[:, 2, 0]  # (B, H, W), constant in time
    D = mean_image_derivs(mi)  # (B, 4, H, W)
    X = torch.cat([mi[:, None], D], 1)  # (B, 5, H, W) basis
    ok = (mi > 0).float()
    w = ok / mi.clamp_min(0.05)
    nb = X.shape[1]
    iu = [(k, l) for k in range(nb) for l in range(k, nb)]
    gram_terms = torch.stack([w * X[:, k] * X[:, l] for k, l in iu], 1).reshape(-1, H, W)  # (B * 15, H, W)
    y = v * (m - mi[:, None])  # (B, t, H, W); 0 where no data
    num_terms = (w[:, None, None] * X[:, :, None] * y[:, None]).reshape(-1, H, W)  # (B * 5 * t, H, W)
    fr = (v.flatten(2).amax(2) > 0).float()  # (B, t): frames with data
    gb, nbx = _box_sums(gram_terms, radius), _box_sums(num_terms, radius)
    own = (D / mi[:, None].clamp_min(0.05)).clamp(-1, 1)  # (B, 4, H, W)
    t = torch.arange(t0, t1, device=x.device)
    lo, hi = (t - 3).clamp(a, b) - a, (t + 5).clamp(a, b) - a
    out = []
    for s in scales:
        half = s if s > 0 else max(H, W)
        g = (_box_sums(gram_terms, half) - gb).view(B, len(iu), H, W)
        G = torch.zeros(B, H, W, nb, nb, device=x.device)
        for j, (k, l) in enumerate(iu):
            G[..., k, l] = g[:, j]
            G[..., l, k] = g[:, j]
        dg = torch.diagonal(G, dim1=-2, dim2=-1)
        G = G + torch.diag_embed(ridge * dg + 1e-6)
        Gi = torch.linalg.inv(G)  # (B, H, W, 5, 5)
        n = (_box_sums(num_terms, half) - nbx).view(B, nb, b - a, H, W)
        cn = F.pad(n.cumsum(2), (0, 0, 0, 0, 1, 0))
        cf = F.pad(fr.cumsum(1), (1, 0))
        n8 = (cn[:, :, hi] - cn[:, :, lo]) / (cf[:, hi] - cf[:, lo]).clamp_min(1).view(B, 1, -1, 1, 1)
        for nn_ in (n[:, :, t0 - a: t1 - a], n8):
            th = torch.einsum("bhwkl,blthw->bkthw", Gi, nn_)
            f = (th[:, 1:] * D[:, :, None]).sum(1) / mi[:, None].clamp_min(0.05)
            out.append(torch.where(ok[:, None] > 0, f, torch.zeros_like(f)).clamp(-1, 1))
    out += [own[:, k, None].expand(-1, t1 - t0, -1, -1) for k in range(4)]
    return torch.stack(out, 1)


def soft_cap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """cap * tanh(x / cap): the identity near 0, smoothly bounded by +-cap."""
    return cap * torch.tanh(x / cap)


def blind_window_stats(m: torch.Tensor, v: torch.Tensor, gap: int, reach: int):
    """Mean, variance and count of m over frames gap < |dt| <= gap + reach.

    m, v: (B, T, H, W), v the validity (0/1), m zero where invalid. Returns
    mean and variance (zero where there are no frames) and the count."""
    T = m.shape[1]
    m, v = m.float(), v.float()
    cs = [F.pad(x.cumsum(1), (0, 0, 0, 0, 1, 0)) for x in (m * v, m * m * v, v)]
    t = torch.arange(T, device=m.device)
    a1, b1 = (t - gap - reach).clamp(0, T), (t - gap).clamp(0, T)
    a2, b2 = (t + gap + 1).clamp(0, T), (t + gap + reach + 1).clamp(0, T)
    s1, s2, n = [c[:, b1] - c[:, a1] + c[:, b2] - c[:, a2] for c in cs]
    nn_ = n.clamp_min(1)
    mean = s1 / nn_
    var = (s2 / nn_ - mean ** 2).clamp_min(0)
    return mean, var, n


def edge_features(m: torch.Tensor, v: torch.Tensor, mi: torch.Tensor, gap: int, reach: int, near: int,
                  frames: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The blind window statistics per side, for ``ModelConfig.edge_features``.

    m, v: (B, T, H, W) movie (0 where invalid) and validity; mi (B, H, W) the
    mean image. Over the past (t - gap - reach <= t' < t - gap) and the future
    (t + gap < t' <= t + gap + reach) frames: log1p(count) / log1p(reach) and
    the count within ``near`` frames of the gap, / near (both 1 in a trial's
    middle, 0 where that side is empty; near is capped at reach, so a frame
    whose window statistics are complete has complete near counts too, at a
    tile's edge as well), and log(side mean / mean image),
    clamped to +-3 (0 where empty). Returns the features (B, 6, T', H, W) for
    the output frames ``frames`` = (t0, t1) (default all), past and future of
    each, and the gates (B, 2, T', H, W): the share of the past and of the
    future side without data, 1 - count / reach (0 in a trial's middle, 1
    where that side is empty). Frames within the gap are never used."""
    T = m.shape[1]
    near = min(near, reach)
    m, v = m.float(), v.float()
    # the near counts get a cumulative sum of their own: sharing one, the gradient of the hidden
    # frames' validity would be a float rounding residue instead of exactly 0 (test_blindspot)
    cm, cv, cn = (F.pad(x.cumsum(1), (0, 0, 0, 0, 1, 0)) for x in (m * v, v, v))
    t = torch.arange(*(frames or (0, T)), device=m.device)

    def span(c, a, b):  # sums over frames [a, b), clamped to the window
        a, b = a.clamp(0, T), b.clamp(0, T)
        return c[:, b] - c[:, a]

    pa, pb, fa, fb = t - gap - reach, t - gap, t + gap + 1, t + gap + reach + 1
    sp, np_, sf, nf = span(cm, pa, pb), span(cv, pa, pb), span(cm, fa, fb), span(cv, fa, fb)
    kp, kf = span(cn, t - gap - near, t - gap), span(cn, t + gap + 1, t + gap + near + 1)
    lmi = torch.log(mi.float().clamp_min(1e-3))[:, None]

    def rel(s, n):  # log(side mean / mean image), 0 where the side is empty
        r = torch.log((s / n.clamp_min(1)).clamp_min(1e-3)) - lmi
        return torch.where(n > 0, r.clamp(-3, 3), torch.zeros_like(s))

    lr = math.log1p(reach)
    feats = [torch.log1p(np_) / lr, torch.log1p(nf) / lr, kp / near, kf / near, rel(sp, np_), rel(sf, nf)]
    return torch.stack(feats, 1), torch.stack([1 - np_ / reach, 1 - nf / reach], 1)


class SlabBlindSpotNet(nn.Module):
    """Past and future causal branches fused pointwise; see the module docstring."""

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        if self.cfg.arm_rate > 1 and (self.cfg.frame_varfac or self.cfg.pool_to_arms):
            raise ValueError("arm_rate > 1 takes maps that are constant in time and the movie alone, not frame_varfac "
                             "or pool_to_arms")
        w = self.cfg.width
        self.past = CausalBranch(self.cfg)
        self.future = CausalBranch(self.cfg)
        self.hp = HalfPlaneBranch(self.cfg) if self.cfg.box and self.cfg.hp_shared else None
        self.hp_views = nn.ModuleList([HalfPlaneBranch(self.cfg) for _ in range(4)])             if self.cfg.box and not self.cfg.hp_shared else None
        n_in = sum(n for _, n in self.cfg.fusion_inputs())  # concatenated in this order in ``head``
        self.fuse = nn.Sequential(nn.Conv3d(n_in, 2 * w, 1), nn.GELU(), nn.Conv3d(2 * w, w, 1), nn.GELU())
        # more pointwise layers after the fusion (fuse_blocks); None keeps checkpoints' keys
        self.fuse_more = _pointwise(w, self.cfg, self.cfg.fuse_blocks) if self.cfg.fuse_blocks else None
        # statistics encoder (stats_width): the context of every pixel, and its modulation of the fusion blocks
        sw = self.cfg.stats_width
        self.stats = StatsEncoder(self.cfg.stats_inputs, sw) if sw else None
        self.fuse_mod = Modulation(sw, w, self.cfg.fuse_blocks) if sw and self.cfg.fuse_blocks else None
        # weighted same-frame pooling (pool_weights): the surround pixels' weights from their context, 1 at the start
        if self.cfg.pool_to_arms and not self.cfg.box:
            raise ValueError("pool_to_arms needs the box model (box_radius >= 0): the pooled surround leaves "
                             "the box out")
        if self.cfg.hp_mod_in and not (self.cfg.box and sw):
            raise ValueError("hp_mod_in needs the box model (box_radius >= 0) and the statistics encoder "
                             "(stats_width > 0)")
        if self.cfg.quiet_pool_weight and not (self.cfg.box and sw):
            raise ValueError("quiet_pool_weight needs the box model (box_radius >= 0) and the statistics encoder "
                             "(stats_width > 0)")
        self.pool_w = None
        if self.cfg.pool_weights:
            if not (self.cfg.box and sw):
                raise ValueError("pool_weights needs the box model (box_radius >= 0) and the statistics encoder "
                                 "(stats_width > 0)")
            self.pool_w = nn.Conv2d(sw, self.cfg.pool_weights, 1)
            # small and different per weighting (weights within a few percent of 1): from equal layers the
            # weightings would get equal gradients and never part
            nn.init.normal_(self.pool_w.weight, std=0.05 / math.sqrt(sw))
            nn.init.zeros_(self.pool_w.bias)
        self.head_mu = nn.Conv3d(w, 1, 1)
        self.head_mix = nn.Conv3d(w, 1, 1)
        self.head_var = nn.Conv3d(w, 1, 1)
        # edge-gated corrections (edge_features): mu and var, for a missing past and a missing future
        self.head_edge = nn.Conv3d(w, 4, 1) if self.cfg.edge_features else None
        for head in (self.head_mu, self.head_mix, self.head_var, self.head_edge):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        # the shared changes' gates (shared_change), one per change: they start at SHARED_START(_DEPTH) in every pixel and frame
        self.head_shared = None
        if self.cfg.shared_change:
            if not self.cfg.box:
                raise ValueError("shared_change needs the box model (box_radius >= 0): the pixel's box leaves the sums")
            self.head_shared = nn.Conv3d(w, len(SHARED_START), 1)
            nn.init.zeros_(self.head_shared.weight)
            with torch.no_grad():
                self.head_shared.bias.copy_(torch.tensor(
                    SHARED_START_DEPTH if self.cfg.shared_images == "depth" else SHARED_START))
        # the gates of the fit's two parts (field_fit): how much more or less than the fit a pixel follows them
        self.head_fit = nn.Conv3d(w, len(FIT_FIELDS), 1) if self.cfg.field_fit else None
        if self.head_fit is not None:
            nn.init.zeros_(self.head_fit.weight)
            nn.init.zeros_(self.head_fit.bias)
        self.log_floor = nn.Parameter(torch.tensor(0.0))  # variance floor, counts^2

    def _features(self, x, wm, wv, n, gs):
        """Output-frame features, all O(1): window mean and variance relative to
        the mean image and to photon noise, the fraction of the window with
        data, log mean image, log variance ratio and log variance factor."""
        mi = x[:, 2].clamp_min(1e-3)
        has = n > 0
        f1 = torch.where(has, torch.log(wm.clamp_min(1e-3) / mi), torch.zeros_like(mi))
        f2 = torch.where(has, torch.log((wv + 1e-6) / (gs * wm.clamp_min(1e-3))), torch.zeros_like(mi))
        f3 = n / (2 * self.cfg.window_reach)
        return torch.stack([f1.clamp(-3, 3), f2.clamp(-3, 5), f3, torch.log(mi), x[:, 4], x[:, 3]], 1)

    def _half_planes(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        """The four half-plane views: (B, 4 * hp_width, T, H, W). The input is
        padded to even size, so the half-resolution grids of all rotations
        line up (row pairs 2i, 2i + 1 in the window's own coordinates). The
        context (statistics encoder) is padded and rotated with the input."""
        H, W = x.shape[3:]
        xp = F.pad(x, (0, W % 2, 0, H % 2))
        cp = None if ctx is None else F.pad(ctx, (0, W % 2, 0, H % 2))
        rot = lambda k: None if cp is None else torch.rot90(cp, k, (2, 3))  # noqa: E731
        if self.hp_views is not None:  # one trunk per direction
            outs = [torch.rot90(self.hp_views[k](torch.rot90(xp, k, (3, 4)), rot(k)), -k, (3, 4)) for k in range(4)]
        elif xp.shape[3] == xp.shape[4] and torch.is_grad_enabled():  # square: one batched pass over the rotations
            # (in inference one rotation at a time, below: a quarter of the memory)
            h = self.hp(torch.cat([torch.rot90(xp, k, (3, 4)) for k in range(4)], 0),
                        None if cp is None else torch.cat([rot(k) for k in range(4)], 0))
            outs = [torch.rot90(hk, -k, (3, 4)) for k, hk in enumerate(h.chunk(4, 0))]
        else:
            outs = [torch.rot90(self.hp(torch.rot90(xp, k, (3, 4)), rot(k)), -k, (3, 4)) for k in range(4)]
        return torch.cat(outs, 1)[..., :H, :W]

    def forward(self, x: torch.Tensor, scale: torch.Tensor | None = None, gain: torch.Tensor | None = None,
                region: tuple[slice, slice, slice] | None = None, aux: bool = False,
                stats: torch.Tensor | None = None, subpixel: torch.Tensor | None = None, shared: dict | None = None,
                fit: dict | None = None):
        """x: (B, n_inputs, T, H, W) from ``make_inputs``; stats: (B, n_stats,
        H, W) from ``make_stats``, for a model with a statistics encoder
        (``stats_width``) and ignored by one without; subpixel: (B, T, 2)
        frame-level subpixel blur for ``subpixel_features``; shared: the fields of the window for
        ``shared_change`` (``shared_features``; None: a field of which nothing is known); fit: the window's
        ``fieldfit.FIELDS``, each (B, T, H, W), for ``field_fit`` (None: no change); scale (B,) the trial
        scale the inputs were divided by; gain (B,) the trial's variance/mean
        ratio in counts; region (frames, rows, cols) limits the output to that
        part of the window (training needs only the loss region, and the
        pointwise layers then run only there). Returns mu and var, each (B, T',
        H', W'), in units of the trial scale, and with aux=True a dict with the
        window mean, the base and the mix."""
        return self.head(self.parts(x, scale, gain, region, stats, subpixel, shared, fit), aux)

    def parts(self, x: torch.Tensor, scale: torch.Tensor | None = None, gain: torch.Tensor | None = None,
              region: tuple[slice, slice, slice] | None = None, stats: torch.Tensor | None = None,
              subpixel: torch.Tensor | None = None, shared: dict | None = None, fit: dict | None = None) -> dict:
        """Everything the pointwise fusion layers get, on the region: the past
        and future branches (hp, hf), the window statistics (wm, wv, n), the
        same-frame context (extra: half-planes, pooled and motion features),
        the per-side statistics and edge gates (edge, gates; None without
        ``edge_features``), the inputs at the output voxels (x), and the scale
        and gain. ``head`` turns them into mu and var; split so that tools can
        swap one path between two windows (tools/edge_windows.py)."""
        B = x.shape[0]
        s = torch.ones(B, device=x.device) if scale is None else scale.to(x.device).float()
        g = torch.full((B,), 10.0, device=x.device) if gain is None else gain.to(x.device).float()
        T = x.shape[2]
        sel = None if region is None else (slice(None), slice(None)) + tuple(region)
        by = fitted = None
        if self.cfg.field_fit:  # the movie without the changes that the field shares
            fitted = (x.new_zeros((B, len(FIT_FIELDS)) + x.shape[2:]) if fit is None
                      else torch.stack([fit[k].to(x.device).float() for k in FIT_FIELDS], 1))
            by = fit_factor(fitted[:, 0], fitted[:, 1])
            x = torch.cat([(x[:, :1] / by[:, None]).to(x.dtype), x[:, 1:]], 1)
            if sel is not None:
                fitted, by = fitted[sel], by[(slice(None),) + tuple(region)]
        ctx = None
        if self.stats is not None:
            if stats is None:
                raise ValueError("this model reads the trial's maps (stats_width): pass stats (make_stats)")
            ctx = self.stats(stats.to(self.stats.inp.weight.dtype))
        xb = x * x[:, 1:2] if self.cfg.mask_branch_inputs else x  # what the branches read
        if self.cfg.norm_channels:
            xb = torch.cat([xb, normalised_channels(x, g / s).to(x.dtype)], 1)
        wk = None  # the weightings of the same-frame pooling: the surround pixels' weights from their context
        if self.pool_w is not None:
            wk = F.softplus(self.pool_w(ctx).float() + SOFTPLUS_ONE)
        wq = quiet_pool_weights(stats) if self.cfg.quiet_pool_weight else None
        wk_all = wq if wk is None else (wk if wq is None else torch.cat([wk, wq], 1))
        xa = xb  # what the past and future branches read
        if self.cfg.pool_to_arms:
            with torch.no_grad():  # the weightings as they are: they learn through the fusion's features
                pooled = pooled_frames(x, self.cfg.box_radius, self.cfg.arm_scales, wk_all)
            xa = torch.cat([xb, pooled.to(x.dtype)], 1)
        k, up, sel_a, T_a = self.cfg.arm_rate, None, sel, T
        if k > 1:  # these two branches on blocks of frames, their outputs interpolated to the region's frames
            xa = lowrate.block_inputs(x, k)
            xa = xa * xa[:, 1:2] if self.cfg.mask_branch_inputs else xa
            if self.cfg.norm_channels:
                xa = torch.cat([xa, normalised_channels(lowrate.block_inputs(x, k), g / s).to(x.dtype)], 1)
            T_a = xa.shape[2]
            t0, t1, _ = (slice(None) if region is None else region[0]).indices(T)
            b0, b1 = lowrate.blocks_for(t0, t1, k, T_a)
            sel_a = (slice(None), slice(None), slice(b0, b1)) + (() if region is None else tuple(region[1:]))
            up = lambda a: lowrate.interpolate(a, b0, t0, t1, k, T_a, dim=2)  # noqa: E731
        hp = self.past(xa, ctx)
        if sel_a is not None:  # crop each branch as soon as it is done (memory)
            hp = hp[sel_a]
        hf = self.future(xa.flip(2), ctx)
        del xa
        if sel_a is not None:  # crop in flipped time, then flip only the cropped part
            ta, tb, _ = sel_a[2].indices(T_a)
            hf = hf[(slice(None), slice(None), slice(T_a - tb, T_a - ta)) + tuple(sel_a[3:])]
        hf = hf.flip(2)
        if up is not None:
            hp, hf = up(hp), up(hf)
        wm, wv, n = blind_window_stats(x[:, 0], x[:, 1], self.cfg.gap, self.cfg.window_reach)
        extra, pooled_w, pooled_q = [], None, None
        if self.cfg.box:  # box blind spot: same-frame context outside the box
            t0 = 0 if region is None or region[0].start is None else region[0].start
            t1 = T if region is None or region[0].stop is None else region[0].stop
            R = self.cfg.hp_temporal_reach
            a, b = max(0, t0 - R), min(T, t1 + R)
            hh = self._half_planes(xb[:, :, a:b], ctx)[:, :, t0 - a: t1 - a]
            pf = pooled_features(x, t0, t1, self.cfg.box_radius, self.cfg.pool_scales)
            extra = [hh, pf]
            if self.cfg.motion_features:  # order: ModelConfig.fusion_inputs
                extra.append(motion_features(x, t0, t1, self.cfg.box_radius, self.cfg.pool_scales))
            if wk is not None:  # the surround weighted by its pixels' statistics
                pooled_w = pooled_features(x, t0, t1, self.cfg.box_radius, self.cfg.pool_scales, weights=wk)
            if wq is not None:  # analytical inverse-excess surround weighting
                pooled_q = pooled_features(x, t0, t1, self.cfg.box_radius, self.cfg.pool_scales, weights=wq)
            if region is not None:
                sp = (slice(None), slice(None), slice(None)) + tuple(region[1:])
                extra = [e[sp] for e in extra]
                pooled_w = None if pooled_w is None else pooled_w[sp]
                pooled_q = None if pooled_q is None else pooled_q[sp]
            extra = [e.to(hh.dtype) for e in extra]
        edge = gates = None
        if self.cfg.edge_features:
            sp = (slice(None),) * 3 + (() if region is None else tuple(region[1:]))  # pixels of the region only
            xs = x[sp]
            tr = None if region is None else region[0].indices(T)[:2]
            edge, gates = edge_features(xs[:, 0], xs[:, 1], xs[:, 2, 0], self.cfg.gap, self.cfg.window_reach,
                                        self.cfg.edge_near, tr)
        sub = None
        if self.cfg.subpixel_features:
            sp_in = (torch.zeros((B, T, 2), dtype=x.dtype, device=x.device)
                     if subpixel is None else subpixel.to(device=x.device, dtype=x.dtype))
            if region is not None:
                sp_in = sp_in[:, region[0]]
            sub = sp_in.permute(0, 2, 1)[:, :, :, None, None]  # (B, 2, T', 1, 1)
        shf = None
        if self.cfg.shared_change:
            tr, rs, cs = (slice(None),) * 3 if region is None else region
            t0, t1, _ = tr.indices(T)
            if shared is None:
                shf = x.new_zeros((B, N_SHARED, t1 - t0, len(range(*rs.indices(x.shape[3]))),
                                   len(range(*cs.indices(x.shape[4])))), dtype=torch.float32)
            else:
                shf = shared_features(x, shared, t0, t1, self.cfg.box_radius, rs, cs, self.cfg.shared_images)
        if region is not None:
            x = x[sel]
            wm, wv, n = (a[(slice(None),) + tuple(region)] for a in (wm, wv, n))
            if ctx is not None:
                ctx = ctx[(slice(None), slice(None)) + tuple(region[1:])]
        return {"hp": hp, "hf": hf, "wm": wm, "wv": wv, "n": n, "extra": extra, "edge": edge, "gates": gates,
                "x": x, "s": s, "g": g, "ctx": ctx, "pooled_w": pooled_w, "pooled_q": pooled_q, "subpixel": sub,
                "shared": shf, "fit": fitted, "by": by}

    def head(self, p: dict, aux: bool = False):
        """mu and var (and with aux the window mean, base and mix) from ``parts``."""
        hp, hf, wm, wv, n, extra, x, s, g = (p[k] for k in ("hp", "hf", "wm", "wv", "n", "extra", "x", "s", "g"))
        gs = (g / s).view(-1, 1, 1, 1)  # gain in scale units: var = gs * mu
        feats = self._features(x.float(), wm, wv, n, gs).to(hp.dtype)
        edge = [] if p.get("edge") is None else [p["edge"]]
        ctx = p.get("ctx")  # the statistics encoder's context at the region's pixels, the same at every frame
        tail = [] if ctx is None else [ctx.unsqueeze(2).expand(-1, -1, hp.shape[2], -1, -1)]
        if p.get("pooled_w") is not None:
            tail.append(p["pooled_w"])
        if p.get("pooled_q") is not None:
            tail.append(p["pooled_q"])
        if p.get("subpixel") is not None:
            tail.append(p["subpixel"].expand(-1, -1, hp.shape[2], hp.shape[3], hp.shape[4]))
        if p.get("shared") is not None:
            tail.append(p["shared"])
        if p.get("fit") is not None:
            tail.append(fit_inputs(p["fit"]))
        # in the order of ModelConfig.fusion_inputs (load_compatible matches columns by it)
        h = self.fuse(torch.cat([hp, hf, feats] + [e.to(hp.dtype) for e in extra + edge + tail], 1))
        for i, b in enumerate(self.fuse_more or ()):
            h = b(h)
            if self.fuse_mod is not None:
                h = self.fuse_mod(i, h, ctx)
        mi = x[:, 2].float()
        wm = torch.where(n > 0, wm, mi)
        mix = torch.tanh(self.head_mix(h)[:, 0].float())
        base = (mi + mix * (wm - mi)).clamp_min(1e-4)
        c_mu, c_var = self.head_mu(h)[:, 0].float(), self.head_var(h)[:, 0].float()
        if self.head_edge is not None:  # corrections for the share of each side's window without data
            e, gt = self.head_edge(h).float(), p["gates"].float()
            c_mu = c_mu + gt[:, 0] * e[:, 0] + gt[:, 1] * e[:, 1]
            c_var = c_var + gt[:, 0] * e[:, 2] + gt[:, 1] * e[:, 3]
        if self.head_shared is not None:
            c_mu = c_mu + shared_correction(self.head_shared(h), p["shared"])
        if self.head_fit is not None:
            c_mu = c_mu + (self.head_fit(h).float() * p["fit"]).sum(1)
        mu = base * torch.exp(soft_cap(c_mu, self.cfg.max_log_correction))
        if p.get("by") is not None:  # with the changes that the field shares
            mu, wm, base = mu * p["by"], wm * p["by"], base * p["by"]
        var = (gs * mu + self.log_floor.exp() / s.view(-1, 1, 1, 1) ** 2) * \
            torch.exp(soft_cap(c_var, self.cfg.max_log_var))
        if aux:
            return mu, var, {"window_mean": wm, "base": base, "mix": mix}
        return mu, var


def fit_inputs(fit: torch.Tensor) -> torch.Tensor:
    """The fit's parts as the fusion reads them: in units of 10%, a common size of the motion's."""
    return (fit * 10).clamp(-5, 5)


def config_from_dict(d: dict) -> ModelConfig:
    """A checkpoint's ModelConfig; checkpoints saved before ``varfac_norm``
    existed used the window median."""
    d = dict(d)
    d.setdefault("varfac_norm", "window")
    d.setdefault("hp_shared", True)  # up to v6: one half-plane trunk for all directions
    return ModelConfig(**d)


def make_inputs(movie: torch.Tensor, mean_image: torch.Tensor, varfac: torch.Tensor, scale: torch.Tensor,
                var_map: torch.Tensor | None = None, gain: torch.Tensor | None = None,
                varfac_norm: str = "trial", frame_varfac: bool = False) -> torch.Tensor:
    """Network inputs from a batch of windows.

    movie (B, T, H, W) in counts with NaN where there is no data; mean_image,
    varfac and var_map (B, H, W), the last a whole-trial map in counts^2;
    scale and gain (B,). Returns (B, 5, T, H, W): movie / scale with missing
    values as 0, a validity flag, mean image / scale, the log variance factor
    (clamped to +-3; see ``ModelConfig.varfac_norm``: with "trial", varfac must
    already be relative to the trial's median, as ``io.TrialFile`` gives it,
    and pixels without a factor get 0), and log(var_map / (gain * mean image)), about 0
    where photon noise explains the variance and positive where events add to
    it. The mean image is a whole-trial average, so it contains each frame
    with weight 1/T; that leak through the blind spot is negligible for trials
    of thousands of frames.
    """
    B, T = movie.shape[:2]
    s = scale.view(-1, 1, 1, 1)
    valid = torch.isfinite(movie)
    m = torch.where(valid, movie, torch.zeros_like(movie)) / s
    mi = torch.nan_to_num(mean_image / s.squeeze(1), nan=0.0)
    if varfac_norm == "window":
        med = varfac.flatten(1).median(1).values.clamp_min(1e-6).view((B,) + (1,) * (varfac.ndim - 1))
        vf = varfac / med
        vf = torch.nan_to_num(torch.log(vf.clamp_min(1e-3)), nan=0.0).clamp(-3, 3)
    elif varfac_norm == "trial":
        ok = torch.isfinite(varfac) & (varfac > 0)
        vf = torch.where(ok, torch.log(torch.where(ok, varfac, torch.ones_like(varfac))).clamp(-3, 3),
                         torch.zeros_like(varfac))
    else:
        raise ValueError(f"varfac_norm {varfac_norm!r}")
    if var_map is None:
        vr = torch.zeros_like(mi)
    else:
        g = torch.full((B,), 10.0, device=movie.device) if gain is None else gain
        ratio = var_map / (g.view(-1, 1, 1) * mean_image.clamp_min(1e-3))
        vr = torch.nan_to_num(torch.log(ratio.clamp_min(1e-3)), nan=0.0).clamp(-3, 5)
    vf4 = vf if vf.ndim == 4 else vf.unsqueeze(1).expand(-1, T, -1, -1)
    if vf.ndim == 4 or frame_varfac:
        vf4 = torch.where(valid, vf4, torch.zeros_like(vf4))
    return torch.stack([m, valid.float(), mi.unsqueeze(1).expand(-1, T, -1, -1), vf4,
                        vr.unsqueeze(1).expand(-1, T, -1, -1)], 1)


def normalised_channels(x: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """Two movie channels that read alike at a dim and a bright pixel, from
    the inputs ``x`` (``make_inputs``) and the gain in scale units ``gs``
    (B,): the deviation of the movie from the mean image as a fraction of
    the mean image, and in units of the photon noise of a frame value at
    the pixel, sqrt(gs x mean image x variance factor). (B, 2, T, H, W), 0
    where there is no data, clamped to +-20. The deviation is from the mean
    image itself, so a frame at its mean reads 0 at any brightness; only
    the denominators floor the mean image, at 0.01 of the trial scale,
    below which the fraction says little."""
    m, v, mi = x[:, 0].float(), x[:, 1].float(), x[:, 2].float()
    dev = v * (m - mi)
    floor = mi.clamp_min(1e-2)
    sd = torch.sqrt(gs.float().view(-1, 1, 1, 1).clamp_min(1e-6) * floor * torch.exp(x[:, 3].float()))
    return torch.stack([(dev / floor).clamp(-20, 20), (dev / sd).clamp(-20, 20)], 1)


def quiet_pool_weights(stats: torch.Tensor) -> torch.Tensor:
    """Analytical inverse-excess surround weight ``1 / (1 + r2 + r3)`` from
    ``make_stats`` output ``stats`` ``(B, C, H, W)``: ``(B, 1, H, W)`` float32
    in ``(0, 1]``, equal to 1 at pixels with photon-noise statistics (or no
    fast maps) and small at active synaptic pixels."""
    s = stats.float()
    r2 = torch.sinh(s[:, 1].clamp(0.0, 8.0)) * (s[:, 6] > 0.5).float()
    r3 = torch.sinh(s[:, 2].clamp(0.0, 8.0)) * (s[:, 7] > 0.5).float()
    return (1.0 / (1.0 + r2 + r3)).unsqueeze(1)


def make_stats(mean_image: torch.Tensor, scale: torch.Tensor, gain: torch.Tensor, slow_rel: torch.Tensor,
               fast_rel: torch.Tensor, fast_skew_rel: torch.Tensor, var_ph: torch.Tensor, *,
               cfg: ModelConfig | None = None, n_fast: torch.Tensor | None = None,
               n_blocks: torch.Tensor | None = None, svd_var_share: torch.Tensor | None = None,
               svd_w1: torch.Tensor | None = None, svd_w2: torch.Tensor | None = None,
               svd_w3: torch.Tensor | None = None) -> torch.Tensor:
    """The statistics encoder's input from a batch of windows: ``(B, C, H, W)``
    where ``C == N_STATS`` by default or ``cfg.stats_inputs`` with extended
    feature groups enabled.

    Base channels (10): ``asinh`` of ``slow_rel``, ``fast_rel``, ``fast_skew_rel``
    (clamped to +-8); ``log(var_ph / (gain * mean_image))`` (clamped to +-3);
    ``log(mean_image / scale)`` (clamped to (-7, 5)); and 5 validity flags.

    Optional channel groups (in ``ModelConfig.stats_input_parts`` order):
    * ``campbell_features`` (2): ``asinh(r3 / sqrt(r2^2 + d^2))`` (event-size
      proxy in photon-SD units) and ``asinh((sqrt(var_ph)/M) * r2^2 * r3 /
      (r3^2 + d^2))`` (positive-skewness-gated mean-activity fraction of M).
    * ``count_features`` (4): ``log(n_fast / 1000)``, ``log(n_blocks / 16)``
      (clamped to +-4) and their two validity flags.
    * ``svd_features`` (5): ``asinh(svd_var_share)`` and ``asinh(svd_w1..3)``
      (length-normalised shared-mode weights) plus one validity flag.
    """
    inside = torch.isfinite(mean_image)
    mi = torch.where(inside, mean_image, torch.ones_like(mean_image))
    zero = torch.zeros_like(mi)

    def squash(a):
        ok = inside & torch.isfinite(a)
        return torch.where(ok, torch.asinh(torch.where(ok, a, zero)).clamp(-8, 8), zero), ok

    a, fa = squash(slow_rel)
    b, fb = squash(fast_rel)
    c, fc = squash(fast_skew_rel)
    fd = inside & torch.isfinite(var_ph) & (var_ph > 0) & (mean_image > 0)
    ratio = torch.where(fd, var_ph, torch.ones_like(mi)) / (gain.view(-1, 1, 1) * mi.clamp_min(1e-6)).clamp_min(1e-12)
    d = torch.where(fd, torch.log(ratio.clamp_min(1e-12)).clamp(-3, 3), zero)
    e = torch.where(inside, torch.log((mi / scale.view(-1, 1, 1)).clamp_min(1e-9)).clamp(-7, 5), zero)
    chans = [a, b, c, d, e] + [f.to(mi.dtype) for f in (fa, fb, fc, fd, inside)]
    if cfg is None:
        return torch.stack(chans, 1)

    if cfg.campbell_features:
        zf = zero.float()
        r2 = torch.where(fb, torch.where(fb, fast_rel.float(), zf).clamp_min(0.0), zf)
        r3 = torch.where(fc, torch.where(fc, fast_skew_rel.float(), zf).clamp_min(0.0), zf)
        d2 = CAMPBELL_DELTA * CAMPBELL_DELTA
        fcamp = fb & fc
        amp = torch.where(fcamp, torch.asinh(r3 / torch.sqrt(r2 * r2 + d2)).clamp(0.0, 8.0), zf)
        ffrac = fcamp & fd
        vph = torch.where(fd, var_ph.float(), torch.ones_like(zf)).clamp_min(0.0)
        sigma_over_m = torch.sqrt(vph) / mi.float().clamp_min(1e-6)
        frac = torch.where(ffrac, torch.asinh(sigma_over_m * (r2 * r2 * r3) / (r3 * r3 + d2)).clamp(0.0, 8.0), zf)
        chans.extend([amp.to(mi.dtype), frac.to(mi.dtype)])

    if cfg.count_features:
        if n_fast is None or n_blocks is None:
            raise ValueError("count_features needs n_fast and n_blocks maps")
        fnf = inside & torch.isfinite(n_fast) & (n_fast > 0)
        fnb = inside & torch.isfinite(n_blocks) & (n_blocks > 0)
        nf_safe = (torch.where(fnf, n_fast, torch.ones_like(mi)) / 1000.0).clamp_min(1e-6)
        nb_safe = (torch.where(fnb, n_blocks, torch.ones_like(mi)) / 16.0).clamp_min(1e-6)
        cf = torch.where(fnf, torch.log(nf_safe).clamp(-4, 4), zero)
        cb = torch.where(fnb, torch.log(nb_safe).clamp(-4, 4), zero)
        chans.extend([cf, cb, fnf.to(mi.dtype), fnb.to(mi.dtype)])

    if cfg.svd_features:
        if any(x is None for x in (svd_var_share, svd_w1, svd_w2, svd_w3)):
            raise ValueError("svd_features needs svd_var_share and svd_w1..3 maps")
        fsvd = (inside & torch.isfinite(svd_var_share) & torch.isfinite(svd_w1)
                & torch.isfinite(svd_w2) & torch.isfinite(svd_w3))
        sh = torch.where(fsvd, torch.asinh(torch.where(fsvd, svd_var_share, zero).clamp_min(0.0)).clamp(0, 8), zero)
        ws = [torch.where(fsvd, torch.asinh(torch.where(fsvd, w, zero)).clamp(-8, 8), zero)
              for w in (svd_w1, svd_w2, svd_w3)]
        chans.extend([sh, *ws, fsvd.to(mi.dtype)])

    return torch.stack(chans, 1)


def make_stats_from_maps(mean_image: torch.Tensor, scale: torch.Tensor, gain: torch.Tensor, maps: dict,
                         cfg: ModelConfig | None = None) -> torch.Tensor:
    """``make_stats`` reading the maps requested by ``cfg`` from a ``dict``; with ``cfg.session_maps`` the same
    features of the session maps (``sess_<map>``, with ``sess_mean`` as their mean image) follow."""

    def part(prefix: str, mean: torch.Tensor) -> torch.Tensor:
        of = (lambda k: k) if cfg is None or prefix else cfg.map_of  # with others_maps, the trial's part alone
        extra = {}
        if cfg is not None:
            if cfg.count_features:
                extra.update(n_fast=maps[prefix + "n_fast"], n_blocks=maps[prefix + "n_blocks"])
            if cfg.svd_features:
                extra.update({k: maps[prefix + of(k)] for k in SVD_MAPS})
        return make_stats(mean, scale, gain, *(maps[prefix + of(k)] for k in MAPS), cfg=cfg, **extra)

    out = part("", mean_image)
    if cfg is not None and cfg.session_maps:  # the session part where the trial has data: the same pixels at
        # training (the loader masks the trial's mean image) and inference (every map masked by the valid pixels)
        sess_mean = torch.where(torch.isfinite(mean_image), maps["sess_mean"], torch.full_like(mean_image, float("nan")))
        out = torch.cat([out, part("sess_", sess_mean)], 1)
    return out
