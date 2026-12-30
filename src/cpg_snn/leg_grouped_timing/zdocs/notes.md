# NOTES: current state, design rationale and the evidence behind it

The curated summary of the project, rewritten as understanding changes: how the system works
now, why it is built that way, the measurements behind decisions, and open questions. What
happened in which chat, and when, is in `history.md`. Code comments keep only the
non-obvious *why*; the reasoning and numbers live here.

**Provenance tags** (read the numbers accordingly):
- **[code]** was a comment in the source before the comments were trimmed; measured in an
  earlier session.
- **[session]** derived in a chat, mostly *toy simulations*, not trained networks. Treat as
  direction, not measurement.
- **[your runs]** observations you reported from real training runs.

---

## 1. The architecture

### Current model: `--arch neuromod_grouped` (`NeuromodGroupedSNN`)
CPG spikes -> **timing layer** (one fixed-threshold, zero-reset LIF per sub-network and CPG
channel) -> G disconnected sub-networks (two spiking layers + an analog readout each); group g
writes only its own gait-table columns. The gait enters only as a vector `gv`
(B, max_gaits) multiplied into weight matrices: `s_gate` (M, G, n_cpg) timing-layer gain,
`film1`/`film2` (M, 2, G, Hg) gamma/beta on both layers, `b_read_gait` (M, G, Ho).
- **Why no embeddings.** Your PI objected to `nn.Embedding`: a lookup table does not fit a
  neuromorphic design and may not map onto Loihi. `gv @ Q` with a one-hot `gv` is exactly the
  row an embedding selects, so this is a change of representation, not of function: the model
  is the legacy one under `drive_source cpg_lif`, `gate_mode none`, `sub_film both`, `sub_ln none`.
  Gamma and `s_gate` scale activations (the neuromodulation framing); beta and the readout
  bias are plain additive inputs. A float `gv` (a mix of gaits) runs on the same path.
- **Removed vs legacy:** the learned CPG->timing router, plain `cpg`, explicit gating, partial
  FiLM, LayerNorm (`sub_ln none` performed about the same as `l2` [your runs]; see §2).
  **Kept as options:** `bias_mode`, `hidden_reset`, `film_mode` (the beta half is always
  allocated, so shapes never depend on the mode), `synaptic`, `readout_gait_bias`.
- **9-tensor state kept** (legacy names and order) for a planned inference shortcut using
  `mem_timing`/`since_upd`, which pass through as zeros. Naming wrinkle: the timing layer's
  membranes are `mem_drive`; `mem_timing` is the unused legacy slot.
- **Gait product** is a broadcast multiply-and-sum, not a matmul (a CUDA matmul may run in TF32
  under precision "high" and round the selected gains); an index outside 0..max_gaits-1 gives
  an all-zero vector, not an error.
- **Legacy:** `--arch timing_grouped` = `TimingGroupedSNN_Legacy`, unchanged and still
  trainable; old configs rebuild as it automatically. `--sub_ln` defaults to None (`l2` for
  legacy and dense, `none` for neuromod); a conflicting value of the four fixed options exits.
- **Verification:** `check_neuromod_equiv.py` compares the new class against the legacy one
  on identical weights (outputs, state, gradients, 16 option combinations); not yet run.
  Indirect evidence [your runs]: a legacy cpg_lif model's inference log matches visualize.py.

### Why it is built this way
- **CPG.** The discrete bursting-LIF CPG replaced a 4-neuron BDF/`solve_ivp` conductance CPG
  (no ODE solver, no chunk/batch mismatch, no ARM/x86 FPU divergence; one `step()` is one
  timestep). Original 4-neuron matrix at `i_app=8`: period ~254 steps, 10 spikes/burst, burst
  ~29 steps (duty ~11%), phase offsets 0.000 / 0.248 / 0.500 / 0.748. [code]
- **No phase input.** The network sees only raw CPG spikes; phase is held in state by
  learnable log-uniform membrane taus. [code]
- **No recurrence.** Within-group recurrent weights (45% of the model) were ablated with
  unchanged free-run RMSE and Val(post-switch). [code]
- **Grouping, not a dense net.** A fixed per-gait permutation of CPG neurons (the earlier
  leg-grouped design) had phase residuals of 0.116-0.133 cycle for 3 of 4 gaits (longer than a
  burst), so it only aligned for `wkF`. `--arch dense` stays as the fully connected ablation. [code]
- **Per-gait parameters, not a shared router.** A shared router with a per-gait FiLM gate was
  expressive enough, yet learned near-identical routings across gaits [code]:
  1. *Competing capacity:* sub-network FiLM carried ~3,072 params per gait against the gate's
     ~44, and sat 1-2 spiking layers from the loss instead of 3-4; each spiking layer
     attenuates gradient by `1/(slope*|x|+1)^2` (~1e-3 at slope 25), so the gait knowledge
     went where it was cheapest and the timing layer became a gait-independent clock.
  2. *Gradient averaging:* with shared weights, gaits wanting different routings cancel.

  Per-gait tables separate gaits; their cost is that `max_gaits` is in every parameter shape
  and nothing transfers between gaits. Routing is deliberately not a permutation: a tripod
  needs 3 legs at one phase and 3 at the opposite.
- **Gait-table layout.** Quadruped: column j and j+4 share a circular phase offset, so leg l
  is columns (l, l+4). Hexapod: leg-major, 3 per leg (coxa, femur, tibia), LF/LM/LR/RF/RM/RR. [code]
- **Units.** The gait tables are in degrees (the oldest models were trained on pulse widths).

---

## 2. Bias modes, natural gating, LayerNorm

- **Voltage vs current bias** are exactly equivalent for an ungated layer with subtractive
  reset (substitute `m' = mem - b/(1-beta)`; identical spike trains, verified numerically).
  Voltage is preferred because a bias current is tonic drive while a threshold offset never
  touches the membrane. The reset still subtracts the fixed `thresh`: resetting by the offset
  runs away (60 vs 75 spikes on the same input). [code]
- **Natural gating** needs three leaks closed: bias current (`bias_mode voltage`), FiLM beta
  (`film_mode gamma_only`), subtractive reset (`hidden_reset zero`). The reset is the expensive
  one: subtraction turns injection *magnitude* into a spike *count* and measured slightly better
  RMSE. The trade: RMSE against a loss surface where alignment is determined rather than lucky;
  with a leak open the loss is partly insensitive to *when* timing spikes land. [code]
- **Cost of natural gating:** a weaker "put the spike here" gradient; the suggested fix, a
  second-order synaptic filter, is `--synaptic`. [code]
- **LayerNorm is not needed** [your runs]: `sub_ln none` performs about the same as `l2` under
  FiLM and natural gating, so the new arch has none. LN sees only the summed pre-activation, so
  it cannot stop one input from dominating (one input's share survives subtracting a mean and
  dividing by a std). What it plausibly did in the old setup [session]: removed the common-mode
  drive of the one-hot gait input, acted as gain control over time, and helped optimization
  through scale invariance. No LN on a timing layer in any case: over 6-16 units the mean *is*
  the signal, and LN(bias) becomes tonic drive once the bias trains away from uniform. [code]
- **Explicit gating (`gate_mode decay`, legacy only)** trains differently though its forward
  pass equals natural gating: the gate is `spk_t` with its surrogate gradient, multiplying it in
  five extra places. A path with k gate factors goes as `s^(1+k)`: up to 6x gradient on a spiking
  step and exactly zero on a silent one, which removes the only route by which "this unit should
  have fired here" reaches the timing layer, biasing spike counts down and making dead timing
  units more likely. [code]

---

## 3. The timing layer (drive LIFs) and its sparsity penalty

This is `cpg_lif`, what the new arch uses.
- **Factorization.** `s_gate` (per gait) times `u` (gait-shared) replaced `w_in_gait` + `w1`:
  rank 1 over gait per (g, c), ~7.5x fewer parameters than a per-gait `w1` at hexapod sizes.
  `u` is the layer-1 weight matrix. [code]
- **`u` init.** Dense at `_W1_INIT` with no `1/sqrt(C)` (that would under-drive layer 1 by
  4.2x, since channels never co-fire). Sparse is worse: at fan-in 2 with random signs 25% of
  units have no positive weight; dense over 18 makes it 2^-18. [code]
- **Design.**
  - *Fixed threshold:* a learnable one reopens the escape completely (at v=0.5 a halved s
    recovers its spike rate exactly).
  - *Zero reset:* a sub-network's units become mutually exclusive, one effective timing neuron.
  - *Fixed tau = 2 burst widths:* residual after a cycle `exp(-n_cpg/2)` (1.2e-4 at n_cpg 18);
    retention across one ISI ~0.9. Gain needed to fire on spike 1..5 of a 5-spike burst:
    1.00 / 0.52 / 0.37 / 0.29 / 0.24.
  - Spike count is a staircase in s (flat over ~94% of its range), so the penalty acts on the
    smooth `|s_gate|`. [code]
- **`s_gate` init** mean 1.1, spread 1%. Exactly 1.0 makes the drive uniform, PR's maximum
  (`dPR/ds` 0.0 there, 3.4e-2 at 1% spread), and with the strict `>` s=1.0 fires on only 2 of 5
  spikes. Small spread because PR is rich-get-richer: a wide N(0.8, 0.4) init let the init's
  strongest channel win 90% of the time vs 52% for a tight one. [code]
- **PR penalty** counts channels, not spikes: it is scale-invariant, so 8 channels at gain 0.30
  and at 1.10 score the same (8 vs 40 spikes/cycle), and it never rewards zero gain.
- **L1 penalty.** Under plain `cpg` it failed: every drive shrank together, compensated by `u`
  and the hidden thresholds (max channel share 0.08 at fanin ~15.8). [code] Under `cpg_lif` the
  escape is bounded, not closed [session, toy; `tau_drive` 20, 5-spike bursts, ISI 2]:

  | gain s | spikes/burst | fires on spike # | `u` gain to match charge | `|s|` penalty |
  |---|---|---|---|---|
  | 1.10 | 5 | 1-5 | x1.0 | 100% |
  | 0.80 / 0.60 | 2 | 2, 4 | x2.5 | 73% / 55% |
  | 0.45 | 1 | 3 | x5.0 | 41% |
  | 0.25 | 1 | 5 | x5.0 | 23% |
  | 0.24 | 0 | - | impossible | 22% |

  Amplitude at burst end can be matched per hidden unit, but not timing: a unit that would fire
  on drive spike k fires on spike 5 instead, and one that would fire on every spike can fire at
  most once. So L1 thins and delays a surviving channel before it prunes it.
- **Stand keeps timing spikes** [your runs]. Stand needs none (the readout bias alone can hold
  the pose), yet trained models spike during it, each spike giving a small (<1 degree)
  transient. Under L1 it spikes less than under PR, but not zero, and at penalty onset some
  sub-networks went fully silent, then regained input: the task gradient wants those spikes.
  Leading hypothesis: they keep hidden state (phase memory) warm for switches out of stand.
  With Adam a small but consistent gradient still moves a parameter, so "the loss saved is
  small" alone does not explain it. Test (not written): zero stand's `s_gate` row and compare
  RMSE in steady stand against the first cycles after stand -> X.
- **Synaptic needs fewer channels** [session toy]: normalized RMSE 0.141 with 6 synaptic
  channels vs 0.290 without; 0.035 vs 0.151 at 12. [your runs]: synaptic on gave fanin ~2.5,
  `nact_` 3-6, same RMSE.
- **Best result so far** [your runs]: cpg_lif at readout tau 5, first order, fully natural
  gating gave the lowest RMSE and val loss on the project, good alignment, no jagged response.
  The same settings with the legacy `--drive_source timing` gave spiky output, dying/saturating
  units, 1-2 vs ~70 spk/cyc across units and no clear alignment.

### Why the learned timing drive struggled [session, toy]
Fitting a gait-like waveform through a fast first-order readout (tau 5), one shared input line
(timing) against separate per-channel lines (`cpg_lif`):

| spikes/cycle | shared line: error / jaggedness | separate lines: error / jaggedness |
|---|---|---|
| 5 | 0.211 / 5.16 | 0.296 / 2.23 |
| 20 | 0.078 / 3.02 | 0.102 / 2.72 |
| 30 | 0.110 / 3.50 | 0.075 / 2.71 |
| 60 | 0.210 / 7.16 | 0.073 / 2.67 |

A single line fits only in a narrow spike-count window (every spike adds the same shape) and is
1.5-3x more jagged, which fits the dead/saturated attractors. Clumping (units firing on
consecutive CPG channels) is a tendency of the shared line, not a requirement.

---

## 4. Taus, readout and CPG facts

- **`tau_readout_max` = period/(2*pi)**: the corner frequency lands on the gait fundamental, so
  the slowest readout still passes ~71% of it; a tau near the period passes ~14-16% (the cycle
  mean). It is an *init ceiling, not a cap*: readout taus are free parameters and can drift, so
  report learned taus next to any swept value (a hard clamp would need fallback "no clamp"). [code/session]
- **Readout width `Ho`** is the size of the temporal basis (each unit has its own tau), not the
  output width; `Ho == Hg` was ~40% of the model at hidden=128. [code]
- **Readout gait bias** is a current into `memo` (not added to `y`), so it fades in over the
  readout tau. `memo` leaks: a level held at ~15 spk/cyc with tau_o 60 sags ~12% between
  spikes. [code]
- **Synaptic filter** (snnTorch `Synaptic` / Loihi CUBA): the step on the spike is smaller by the
  filter's peak-to-initial ratio, ~3.9x at alpha = beta = 0.9. `--tau_syn_max` = period/16 is a
  guess. [code]
- **CPG facts.** `from_fb_weight = -1e6` confirmed for N=3/4/6. R=1.0 is unsatisfiable. N=18 is
  a zeros-matrix placeholder usable only with `--fake_cpg`. [code] `--i_app` default is 16 (was
  8; configs record their own `cpg.i_app`, replay falls back to 8.0 without it). Periods at
  i_app 8 and the current cpg.py: N=4 254, N=6 262, N=18 83; fake N=4 80, N=6 120, N=18 360
  [session; not re-measured at 16]. A replay usually starts mid-burst and `burst_onsets` keeps
  the first spike, so the first onset is spurious (N=6: first interval 101, then 262); training
  starts at the third onset, viz at a restart after the second (`replay_from_restart`).

### Legacy learned timing layer (`--arch timing_grouped --drive_source timing`)
Kept because legacy runs can still train. [code]
- **Per-gait calibration** against the *minimum* rate across gaits saturates: over 24 draws of
  the real init it left max-over-gaits rates 3-10x over the [1, 5] band (20-48x when one gait's
  column summed near zero). A unit at the ceiling sits where the surrogate is down 1e2-1e3x, and
  Adam's scale invariance means even a 10,000x larger `--spike_stats_lambda` barely moves it.
  Hence `_SAT_FRAC` (a pair sat at 86% of the ceiling, which a 0.9 threshold would miss).
- **Band as a fraction of the period, not the ceiling**, so `--cpg_refrac_main` cannot smear the
  same count over more steps unnoticed.
- **min_count floor** (a hinge; a linear term has the same gradient as no floor): without it the
  penalty prunes units to zero, unrecoverable through the task loss. `--spike_stats_lambda`
  ~8.5e-4 at ~17% duty is comparable to a converged task loss of ~1e-3.
- **`tau_timing_max` = one inter-burst gap**; **`timing_reset subtract`** re-fires on silent
  steps (~50% more spikes per burst) and caused the over-firing.
- **No FiLM on this timing layer:** with a free per-gait `W_g`, gamma is absorbable
  (verified to 1e-16); only the per-gait bias is not.
- **`--sub_film none`** leaves the FiLM tables allocated (~19% of params) with no gradient.

---

## 5. Training and evaluation mechanics

- **Val numbers before the warm-up-mask fix are not comparable** to later ones: the cold-start
  transient after every per-epoch `init_state` used to be scored (under `--synaptic`, val loss
  ~10x higher at unchanged RMSE, and `best_model.pt` chosen on that artifact). `mark_all_reset()`
  fixes it; val is weighted by valid steps. [session]
- **Lambda schedule** [your runs]. *Ramp from epoch 1, warmup 30 (no synaptic):* fanin90 ~16 at
  init, 12-14 at epochs 10-20, 3-5 at 30, then back to ~8 and flat; `nact_` dipped to 3-10 then
  recovered. *Hold 50 + warmup 20, synaptic on:* fanin90 ~16 until epoch 50, ~2 by epoch 60 and
  stayed; `nact_` 2-4. Reading [session]: the dip is overshoot (PR is rich-get-richer and Adam
  revives channels the task still needs); with a hold the task has already spread the gains, so
  PR starts with a large gradient (toy: 0.034 at 1% spread, 0.19 at 5%, 0.38 at 10%).
- **Gait switches in training** [code; session replication]: `StreamSampler` switches after
  uniform `--switch_min`..`--switch_max` steps (600-3000), independent of phase; switch phases
  are uniform over the cycle. With `--settle 100`, ~5.6% of steps are post-switch. `settle` is
  only the `val_post_switch` metric window, a fixed step count, so it covers different cycle
  fractions at different periods (0.83 cycle at 120, 0.28 at ~352). Adam does not undo a
  change in post-switch share: every parameter is shared, so the gradient mix follows the
  step mix. Part of the post-switch error is the readout lag after an instant target jump.
- **Mixed gait vectors.** On a model trained only on one-hot gaits [your runs]: mixing gaits
  with *different* footfall order (tripod + tripod_right) gives nonsense (two femur swings per
  cycle, the two orders superimposed); mixing gaits with the *same* order (forward + left, or
  backward + right, of tripod or ripple) walks diagonally on the robot at 0.5/0.5, 0.67/0.33
  and 0.33/0.67. The plain table blend walks very convincingly; the network matches it in
  femur/tibia but not coxa, and drifts in heading (worse at 0.67/0.33 than 0.5/0.5; pure
  forward also drifts slightly). Holding `s_gate` at tripod and mixing only the decoder was
  equal or slightly worse. Tripod and tripod_left share timing but their timing-layer spikes
  differ in some sub-networks.
- **Weights sum to 1, not unit norm** [session]. `_modulate` makes `s_gate`, FiLM and
  `b_read_gait` linear in the gait vector (no normalization anywhere; `gait_vector` passes
  floats as-is), so sum-to-1 weights give a weighted average of the learned per-gait values.
  0.71/0.71 scales every shared gain and bias 1.41x past training. In tables, sum-to-1 weights
  (w, 1-w) give direction atan2(1-w, w) (0.67 left -> 63.4 deg, not 60) and stride
  L*sqrt(w^2+(1-w)^2) (0.71L at 0.5/0.5); unit norm restores L but also scales the neutral pose
  and foot lift by 1.41, since only the horizontal stride adds like a vector. Fix stride
  length with its own input, not the gait-vector norm. [your runs] 0.71/0.71 network output
  looks reasonable, but the 1.41x `b_read_gait` offsets the mean pose.
- **Low-magnitude vectors still move slightly** [your runs: 0.1/0.1, 0.01/0.01; session sim].
  Drive LIFs integrate sub-threshold charge. Fake N=6 CPG (tau_drive 40, decay 0.975, 10
  spikes/burst, ISI 2): no timing spikes below s_eff ~0.117; 0.118 fires every 3rd cycle,
  0.120 every 2nd, >=0.125 every cycle, always on the burst's last spike (~8% of the charge
  survives the inter-burst gap). Matches the lagged, once-per-cycle or every-other-cycle
  movement observed.

---

## 6. Alignment scores

- **Derivatives come from the smooth table at each step's exact phase**, not the per-step
  target (a staircase): on a 512-row table at 180 steps/cycle, 8.4% (1st) and 143% (2nd
  derivative) error from the staircase vs 0.1% / 2.1% from the table. [session]
- **Velocity and corner scores are chance-anchored**: `S = (spike-weighted mean of w - mean of
  w) / (max w - mean w)`, so random placement scores ~0. Per-step credit is a decayed *maximum*
  (horizons: 3 steps velocity, 1 corner). [session] Test bump (flat, elliptical swing; velocity /
  corner): corners only 0.70 / 0.36; dense inside the swing 0.07 / -0.01; random ~0. An ellipse
  is steepest at its ends. [session]
- **The rate score has no fixed chance level** (fraction of CPG phases whose quantized spike
  rate matches the quantized velocity; 0..1) [session, project code on fake CPG + drive LIF, 300
  draws]: random gains U(0,1.05) 0.09-0.25 (C=6/10-spike vs C=18/5-spike), "all on" 0.17-0.67,
  "one channel on" 0.61-0.69 on a joint flat 70% of the cycle; a min of exactly 0 is normal. Read
  it against a per-row shuffled baseline (not implemented), not against 0.
- **Stand scores n/a by construction**: all three scores are NaN when the demand is flat or
  zero, so a motionless gait has no alignment. The "[N with no input]" count in
  `alignment_section` counts NaN velocity scores, so it also counts flat demand (it reports
  every sub-network for stand although they spike).
- **Observed** [your runs]: velocity/corner around +-0.25, mean ~0; well-placed sparse spikes
  next to sub-networks with no alignment; alignment does not change RMSE, so nothing in the
  objective rewards it. Whether it is seed- or task-determined is untested (the seed test).
- **Readout tau and alignment** [session]: for bump-like joints a shorter readout tau should
  improve alignment; for sinusoid-like joints the velocity score may peak at an intermediate tau
  as spikes move to the extremes. The inverse-filter "demand" |velocity + position/tau| is an
  exact identity for a first-order readout, but is not adopted as a score (you distrusted it
  earlier); a swing/stance score from IK footfalls is pending.

---

## 7. Tooling notes

- **Runs.** The config is written before training and completed at the end; `epoch0.pt` and
  `epoch<N>.pt` snapshots are loadable mid-run. `--ckpt <n>` loads another snapshot and writes
  to `viz_<ckpt>/`. `--scores_only` computes only the alignment tables. Reconstruction runs in
  the viz step, which writes the RMSE back into the config. ONNX is commented out throughout
  (`--export_onnx` is an unknown flag).
- **Loading.** Run files load from `RUN/model/` first, then `RUN/`, each file separately, so a
  stale `model/` copy silently wins. Config fallbacks fill options an old config lacks; a
  checkpoint whose parameter *layout* changed needs an entry in `run_io.upgrade_state_dict`
  (current: `w1` (G, Hg) -> (G, 1, Hg) for checkpoints from before timing_map's K axis).
- **Robot.** `inference.py` publishes with `position_unit = "deg"` and rospider converts.
  Publishing degrees as "pulse" pins every leg near one end of travel. Gait switching:
  `--gait_switch` none / schedule / keyboard / gesture, several at once (last writer wins).
  Offline check before touching the robot: `--no_robot --log_joints`, compared with visualize.py.
  `--gait_mix NAME=W ...` feeds a fixed float gait vector; `--publish_table_mix` publishes the
  same blend of gait tables at the live CPG phase instead of the network (checked equal to
  `build_targets` to 5e-7 deg). Without `--log_joints` no new log is written and
  `compare_gait_mix.py` silently reuses the newest old one.
- **Sweeps.** `outputs/zsweeps/<name>/`: `runs.csv` plus `results/` (RMSE per gait, alignment
  per gait, a reconstruction + spike-carpet figure per run); `--results_only`, `--no_results`.
- **Outputs layout.** Runs are filed as `outputs/<phase>/<run>` by `common.RUN_PHASES`
  (rules on arch, drive_source and the config's `model` string; first match wins; add a row for
  a new phase). train.py writes there unless `--out_dir` starts with a phase folder or
  `zsweeps/`. visualize.py, inference.py and compare_gait_mix.py take a bare run name and look
  in `outputs/<name>` first, then the phase folders (a name in two phases is an error).
  Existing runs were filed once by a since-deleted `sort_outputs.py`; their configs still
  record the old `run.out_dir` (not used to load).
- **Visualization.** `--timing`, `--recon`, `--transitions` (default 1) select sections;
  `--timing 0 --recon 0` gives transitions only. Every window starts on a gait-table restart:
  `replay_from_restart` crops the replay so step 0 is one, and windows sit a whole number of
  periods in or are snapped with `restart_at_or_after/_before` (sweep.py and compare_gait_mix.py
  too). Diagnostic `transitions.png`: random segments (`--transition_min_cycles` 1.5 /
  `--transition_max_cycles` 3.0 / `--transition_seed`), legs 0 and 1; `transitions_continuous.png`
  ramps the gait vector (`--transition_ramp_cycles`, neuromod only). Publication: `transitions`
  (switches on restarts) and `transitions_random`.
- **Bugs worth remembering:** the `cpg` branch once rebound `C` (output columns) to the CPG
  width, so only sub-network 0 reached the loss; any checkpoint with `w_out` shaped
  `(G, Ho, n_cpg)` is void (`assert C == len(group_cols[0])` guards it). `hidden_reset` was read
  by `build_model_from_cfg` but never written, so zero-reset checkpoints reconstructed as
  subtractive. `python train.py --help` crashed on a lone `%` in a help string.

---

## 8. Open questions and ideas

- **Continuous gait conditioning** (the long-standing todo). Plan from the 2026-12-14 chat:
  generate intermediate-value training data (Cartesian gait generator + IK, keeping joint angles
  as the output); condition the timing layer on discrete pattern and the decoders on continuous
  values plus pattern (a strict split is an ablation to try later; step frequency comes from the
  CPG drive, not the decoder); start with linear conditioning and add a small hypernetwork only
  if held-out values fit poorly. Compare joint-space vs Cartesian midpoints via FK (not done).
  Zero-shot diagonals work (see 5); the table blend is the reference to report against, with
  robot metrics (achieved direction, heading drift, speed) per weight. Next: Change 2, discrete
  pattern -> timing layer and readout bias; continuous (direction, stride length) plus pattern
  -> decoders. Caveat: any mean-pose difference between directions (e.g. a different mean coxa
  when crab walking) must then come from the continuous inputs. Rejected: per-gait readout
  matrices (would force same-footfall gaits to share hidden spikes; the hidden layers should do
  the interpolating). Stronger experiment: train tripod in all four directions plus ripple
  forward and backward, then test ripple left/right zero-shot (needs Change 2; both ripple
  footfall orders seen; real held-out ground truth exists). Also: collect the robot
  generator's true diagonal gait to check the blend; a Cartesian generator + IK for
  intermediate training data (separate chat).
- **Loihi:** multiplicative gain (gamma, `s_gate`) is not a plain additive synapse; how it maps
  (e.g. a per-neuron gain or threshold set by the gait signal) is unchecked.
- **Tests not yet run:** the seed test; shorter `--tau_max` / readout tau; the stand ablation.
- **Post-switch error.** Try more frequent switches (`--switch_min/--switch_max` ~1.5-4 cycles,
  ~30% post-switch) and read `transitions.png`: error that decays within the readout tau is lag,
  error that persists for most of a cycle is trainable. Possible additions: `--settle_cycles`
  (fallback 100 steps), `--post_switch_weight`.
- **`phase_zero`** has no recorded purpose. The only thing it can change is where table
  features fall relative to the CPG bursts (rotations by multiples of 1/N just relabel
  channels). Sweep it over [0, 1/N) or remove it, after checking saved configs for non-zero
  values.
- Weight the task loss by joint speed (gives spikes a reason to land during fast motion).
  Alignment as a reward term was rejected: it should be emergent; maybe a selection criterion
  for a genetic search (evolutionary training was researched 2026-11-09, not tried).
- RigL/SET-style regrowth, or mask-then-fine-tune after pruning (silent channels are exactly
  zero, so masking changes nothing at the moment it is applied).
- A circular-window concentration penalty treating adjacent channels as equivalent (set aside:
  one window per sub-network is restrictive).
- Unifying the model builder (config -> model in training too): shelved.