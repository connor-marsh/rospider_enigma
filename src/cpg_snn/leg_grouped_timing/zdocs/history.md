# History

One dated entry per chat, newest first. Only ever added to; the curated summary is notes.md.
Dates are when a chat was last active. Entries marked *Backfilled* were reconstructed from
chat search on 2026-12-15: they hold what the search returned, so they can be incomplete,
and "not recorded" means the search did not show it, not that nothing happened.

---

## 2026-12-30: Continuous gait mixes, gait-mix tooling, transition figures, replay aligned to table restarts

**Done**
- Discussed continuous gait conditioning (foot-space output vs joint space; Change 2: discrete
  pattern -> timing layer, continuous -> decoders; linear vs hypernetwork conditioning). Decided
  on sum-to-1 gait weights; rejected per-gait readout matrices; deferred Change 2.
- `compare_gait_mix.py` (new): compares an inference log with a weighted blend of gait tables
  built as training builds targets; per-joint RMSE vs the mix and each pure gait, best lag;
  saved grid figure plus a pop-up per leg (mix vs inference | pure gaits). Later: the phase
  starts at the log's second onset, and the plot window starts on a table restart.
- `inference.py`: `--gait_mix NAME=W ...` (fixed float gait vector), `--publish_table_mix`
  (publish the table blend at the live CPG phase; `TableMix`). Replaced the commented
  hard-coded gait vector.
- Diagnostic `transitions.png` (replaces the per-pair `transition_*.png`): one run through
  `--transition_seq` (default all gaits), random segment lengths
  (`--transition_min_cycles` 1.5, `--transition_max_cycles` 3.0, `--transition_seed`), legs 0
  and 1 (6 axes), console RMSE over the first cycle after each switch. `--transitions` pairs
  arg and `_transition_pairs` removed. `transitions_continuous.png`: same switches with a
  linear gait-vector ramp (`--transition_ramp_cycles` 0.5) and blended targets (neuromod only).
- viz flags: `--timing`, `--recon`, `--transitions` (all default 1); recon/transitions now run
  before the timing sections so `--timing 0` stops early.
- Publication: `fig_reconstruction`/`fig_transitions` targets via `gt_degrees` (phase + 
  `phase_zero`, tables at `target_rows`); `transitions` switches on table restarts;
  new `transitions_random` (diagnostic schedule and seed).
- `cpg.py`: `replay_from_restart` (replay cropped so step 0 is a gait-table restart, after
  the second onset), `table_restarts`, `restart_at_or_after/_before`. Used by
  run_visualization, run_publication and sweep.py; viz `t_lo`/warm-up, `t_eval` and the
  transitions window snap to restarts.
- docs/notes.md §5/§7/§8 updates for the gait-mix results.

**Files changed**
DELIVERED: compare_gait_mix.py 35f9ef2dd4d7, inference.py 1eb5a32f7648, submodules/plotting.py 40938c7a43d5, submodules/viz_pipeline.py 90ddb5aab04b, submodules/cpg.py 1b378b558801, sweep.py 2c241c391593, docs/notes.md 95673e858d39

**Results / measurements**
- Robot [your runs]: same-footfall mixes (forward/left, backward/right; tripod and ripple) walk
  diagonally at 0.5/0.5, 0.67/0.33, 0.33/0.67; table blends walk very convincingly; network
  mixes match femur/tibia, miss coxa, drift in heading (worse at 0.67/0.33). Different-footfall
  mix (tripod/tripod_right) gives two femur swings per cycle. Fixing `s_gate` at tripod and
  mixing only the decoder: equal or slightly worse. 0.71/0.71 network output reasonable, but
  `b_read_gait` scaled 1.41x offsets the pose.
- 0.1/0.1 and 0.01/0.01 still move slightly (accumulation in the drive LIFs; sim thresholds in
  notes §5). Earlier "identical outputs" at 0.001 was a reused log (`--log_joints` missing).
- `TableMix` lookup equals `build_targets` to 5e-7 deg (real and fake CPG, non-zero phase_zero).
- Old publication target indexing vs training: real CPG off by about a quarter cycle (N=4
  +65 rows, N=6 -86 rows at the then-current cpg.py); fake CPG exact. New lookup: 3e-6 deg.
- StreamSampler switch phases are uniform over the cycle (replicated, 3,492 switches; 9-11%
  per tenth). Default switch_min/max 600/3000 with settle 100: ~5.6% of steps post-switch.
- Real CPG replay starts mid-burst: the first counted onset is spurious (N=6 intervals 101,
  then 262; N=18 79, then 83; i_app 8). Training is unaffected (`t_lo = onsets[0][2]`).
  Periods at i_app 8, current cpg.py: N=4 254, N=6 262, N=18 83; fake N=4 80, N=6 120, N=18 360.
- `replay_from_restart`: every multiple of the period is a restart for fake and real, N 4/6/18,
  phase_zero 0 and 0.3; phase identical to the uncropped replay. No torch in the sandbox:
  figures not rendered end to end.

**Decisions**
- Gait-vector weights sum to 1 (not unit norm); stride length gets its own input later.
- Hidden layers do the interpolating: no per-gait readout matrices.
- Every figure window starts on a gait-table restart unless intentionally random.
- `--i_app` default changed to 16 in train_args (your change). Configs record their own
  `cpg.i_app`, so older runs replay as trained; replay_cpg falls back to 8.0 only for configs
  without it.

**Open threads / next steps**
- Change 2 (pattern -> timing layer + readout bias; direction/stride + pattern -> decoders);
  then the ripple left/right zero-shot experiment. Robot metrics per weight (direction, heading
  drift, speed). Collect the generator's true diagonal gait; FK/IK and a Cartesian generator
  (separate chat).
- `--settle_cycles` (settle as a fraction of the period; fallback 100 steps): not added.
- Post-switch error: try `--switch_min/--switch_max` ~1.5-4 cycles; check whether the error
  decays within the readout tau (lag, not trainable) or persists (trainable). A
  `--post_switch_weight` does not exist.
- `phase_zero`: sweep over [0, 1/N) or remove (check saved configs for non-zero values first).
- `run_visualization` could move its inline computation into helpers like run_publication.
- Upload this chat's delivered files to the project (plotting.py 40938c7a43d5 is the latest).
- i_app 16: periods and the restart spacing not re-measured at the new default.

## 2026-12-24: Sorting outputs into project phases

**Done**
- `sort_outputs.py`: lists every run in `outputs/` with its phase and the config values that
  decided it; `--sort` moves runs into `outputs/<phase>/<run>`. Skips `EXCLUDE`
  (`neuromod_grouped_switching`, `zsweeps`) and non-run folders; leaves unclassifiable runs in
  place as `unsorted`; re-checks runs already in phase folders; never overwrites. One-off:
  you ran it, then deleted it.
- Phase table `RUN_PHASES` in `common.py` (first match wins; add a row for a new phase):
  `1_leggrouped_permutation` (model `cpg_lif_leggrouped_stateful`), `2_dense`,
  `3_timing_grouped_og` (timing_grouped, drive_source `timing` or not recorded; includes the
  shared-router runs), `4_cpg_drive`, `5_cpg_lif_drive`, `6_neuromod_grouped`.
- New training runs write to `outputs/<phase>/<out_dir>` (`run_out_dir`); `--out_dir` starting
  with a phase folder or `zsweeps/`, empty, or matching no rule is used as given.
  `setup` now resolves arch args before making the folder.
- `visualize.py`, `inference.py`, `compare_gait_mix.py` find runs with `find_run_dir`: the plain
  `outputs/<name>` first, else the one phase folder holding it (several = error).
- Help texts updated (train_args `--out_dir`, viz_pipeline / inference / compare_gait_mix
  `--model_dir`); fixed the `visualize.py` usage example `--model_dir outputs/run7`.
- Docs: FILES.md (new common names, outputs layout); notes.md §7 "Outputs layout".

**Files changed**
DELIVERED: compare_gait_mix.py 78e8716346c1, inference.py 120843010cfd, submodules/viz_pipeline.py e1c794e4f5e6, visualize.py 173f8997b6fb, submodules/common.py b4040b0f2150, submodules/train_pipeline.py 29a63a52c55b, submodules/train_args.py 92e404ccc48b, sort_outputs.py bd763cb3fc4f (since deleted), docs/notes.md 1309b37ea006, docs/FILES.md ea1b36769da5, docs/history.md (this file)

**Results / measurements**
- Config survey (your one-liner): every run in leg_grouped_timing has a `model` string;
  `drive_source` is not at the top level (it lives in `model_detail` / `args`).
  `recurrence`, `no_reccurence`, `remove_groupings` are `cpg_lif_leggrouped_stateful`,
  config_version 2, no `arch`. Router runs: `hexapod_cluster_timing`, `hexapod_timing_with_hidden`.
- Path helpers and sorter tested on mock outputs folders (no torch in sandbox; train/visualize
  not run end to end).

**Decisions**
- Phase from config values, not run names; shared-router runs stay in og timing.
- BDF-CPG runs live outside leg_grouped_timing; out of scope.
- No opt-out flag for phase routing; a phase-folder or zsweeps/ prefix bypasses it.

**Open threads / next**
- `neuromod_grouped_switching` was excluded from sorting and stays at the top level;
  restarting it with the new code would put it in `6_neuromod_grouped/`.
- `common.py`'s RUN_PHASES comment still mentions sort_outputs.py.
- notes.md §7 "Known bugs" (`plot_transition` overwriting `transition.png`) is obsolete since
  the transitions rewrite; drop it in a later notes update.

---

## 2026-12-15 (started ~2026-11-17): neuromod_grouped arch, stand alignment n/a, robot units fix

**Done**
- Reframed gait conditioning as neuromodulation: new `NeuromodGroupedSNN` (`--arch neuromod_grouped`,
  now the default). Every nn.Embedding replaced by gait vector x weight matrix (`s_gate`, FiLM
  gamma/beta on l1+l2, readout bias); index or float mixed vector accepted. Old class renamed
  `TimingGroupedSNN_Legacy` (`timing_grouped`), code unchanged, still trainable. Added
  `common.is_grouped`, `train_pipeline._resolve_arch_args`, `run_io.upgrade_state_dict`.
- Diagnosed stand's "n/a" alignment and "[18 with no input]": flat demand, not missing spikes.
- Simulated rate-score baselines with the project's scoring code.
- Robot: pre-K checkpoints failed to load (w1 (G,Hg) vs (G,1,Hg)); fixed in load_run. Newer
  models flipped every leg: tables are in degrees but inference published as "pulse"; switched
  to "deg".
- Started this history file; backfilled the earlier chats; rewrote notes.md as the curated summary.

**Files changed**
DELIVERED: submodules/model.py c9533b007cd4, submodules/common.py fbd59c927f2a, submodules/run_io.py 81980b11e7e8, submodules/train_pipeline.py 552615304969, submodules/train_args.py 7380c05e31cb, submodules/viz_pipeline.py da331e758a7c, submodules/training.py dc5916b5b02b, submodules/analysis.py 426e32b5a7cd, train.py 512fdb01115c, check_neuromod_equiv.py 6d4029315029, inference.py 8cb425c8d215, docs/FILES.md add657127e2b, docs/notes.md d20ca2cc34b5, docs/history.md (this file)
(viz_pipeline, training, analysis were later merged with the 11-20 chats' versions in the repo.)

**Results / measurements**
- Rate score chance is not 0 and not fixed: random gains U(0,1.05) score 0.09-0.25 depending on
  CPG layout (C=6/10-spike vs C=18/5-spike) and waveform; "all on" 0.17-0.67; "one channel on"
  0.61-0.69 on a sharp-swing joint. Observed mean ~0.25 is at random-gain level for C=18.
- Stand under L1: fewer timing spikes than PR but nonzero; at penalty onset some sub-networks
  went fully silent, then regained input (suggests the spikes serve a purpose, e.g. transitions).
- Pre-K legacy checkpoint loads with the w1 upgrade and walks on the robot. Legacy cpg_lif
  inference log (`--no_robot --log_joints`) matches visualize.py exactly.

**Decisions**
- Arch selected by `--arch` string, not a flag; `sub_ln` default None (l2 for legacy/dense).
- Kept 9-tensor state (mem_timing/since_upd for a planned inference shortcut).
- Gait product as broadcast multiply-sum (avoids TF32 rounding); one-hot via arange compare.
- `position_unit = "deg"` hardcoded; no automatic unit detection (pulse-trained models retired).

**Open threads / next**
- Run `check_neuromod_equiv.py` (never run: no torch in sandbox).
- Test neuromod model on the robot with "deg"; confirm rospider accepts exactly "deg".
- Stand ablation script (zero stand's s_gate row; RMSE in stand / post-switch windows) and
  `transition.png` overwrite fix: proposed, not written.
- Rate score per-row shuffle baseline; relabel "[N with no input]" (counts flat demand too):
  proposed, not done.
- Training with mixed gait vectors; Loihi mapping of multiplicative gain.

---

## 2026-12-14: Continuous gait conditioning with neuromodulation
*Backfilled.* https://claude.ai/chat/8ad11235-9899-4313-a98c-4155c36ca433

**Done** Analyzed why a 0.5/0.5 tripod + tripod_right gait vector gave nonsense output, and
your two proposed changes (foot-xyz modality + IK; discrete-only timing / continuous-only
decoder conditioning). Wrote `compare_gait_mix.py` (mix vs pure gaits, per-joint pop-up).

**Files changed** DELIVERED: compare_gait_mix.py d653158b57f0

**Results / reasoning**
- Likely causes of the nonsense: the model never saw a mix (one-hot-only training); the mix
  averages `s_gate`, and spike count is a staircase in the gain, so the timing layer emits a
  pattern neither gait trained on; tripod and tripod_right were learned independently, so
  their encodings need not interpolate.
- Joint-space interpolation is not inherently invalid; for nearby gaits FK is near-linear
  over the difference. Suggested using Cartesian generation + IK to make training data at
  intermediate values while keeping joint angles as the output.
- Strict split caveats: step frequency/duty factor belong to timing (frequency from the CPG
  drive); a continuous-only decoder must infer gait style from timing spikes, which only
  works if timing inputs differ wherever targets differ.
- Linear conditioning is probably enough to start (linear beta = an extra input); the todo's
  `Embedding ⊕ continuous → Linear → ReLU → Linear(2H)` is a small hypernetwork, to add only
  if held-out values fit poorly.

**Open** Test: hold `s_gate` at one gait and mix only FiLM/readout; print
`|s_tripod - s_tripod_right|`; FK check of joint-space vs Cartesian midpoints; generate
intermediate-value training targets.

---

## 2026-11-20: Gesture-based gait switching implementation
*Backfilled.* https://claude.ai/chat/6196c151-8b74-4671-9247-76aa4c29b69c

**Done**
- Gesture gait selector in `inference.py` (MediaPipe): three gestures pick the base gait
  (stand / tripod / ripple), the others the direction; 5 consecutive frames to confirm; BGR->RGB
  fix; no video rendering. Several selectors can run at once (last writer wins).
- `live_visualization.py`: both senders build frames through one `_pack_frame` helper that
  coerces widths (fixed a mis-split frame with 6-value timing input); remote client got `n_joints`.
- `NeuromodGroupedSNN.step` returns `aux = (x, spk_d)`; inference sends one timing spike per
  sub-network for this arch.

**Files changed** DELIVERED: inference.py a4c2dc385cf3, live_visualization.py c58d1c825b88, submodules/model.py 978755077cd9

---

## 2026-11-20: Sweep.py parameter counts and results analysis
*Backfilled.* https://claude.ai/chat/3aba12e2-96b6-4fb5-b4b6-018928264886

**Done**
- Simplified GPU availability to a basic estimate.
- Sweep results in `outputs/zsweeps/<name>/results/`: CSV of overall RMSE, RMSE per gait and
  alignment per gait per run; a reconstruction figure per run (one femur, coxa and tibia from one
  gait, 2-3 cycles, same random pick for every run) with the timing spike carpet. All results code
  lives in `sweep.py` (imports torch only when results run); `--results_only` / `--no_results`.
- New "rate" alignment score (spike-rate level per CPG phase vs velocity level), in
  `alignment_scores.csv` and `alignment_history.png`.

**Files changed** DELIVERED: sweep.py 9873f00ca973, visualize.py 64b909ecd24b, submodules/analysis.py 417b33d77e7a, submodules/viz_pipeline.py 9492e5fa2285, submodules/plotting.py 994b416bf803, submodules/training.py 2b3fc051cca2

---

## 2026-11-20: Methods section update for neuromorphic hexapod paper
*Backfilled.* https://claude.ai/chat/12218db3-9b0e-4255-98be-33d3aef359bd

**Done** Reviewed the whole .tex draft and rewrote the Methods section for the current
architecture (CPG/MOTIF subsections left to Vishnu). Produced a 21-item paper to-do list.

**Files changed** None in the repo (paper text in the chat).

**Open (from the paper list)** Empty abstract (the commented one describes the old Bittle
system); introduction claims out of date (gait "embedding", "L1 penalty per spike", gait only
in timing + FiLM); discussion carried over from the old quadruped paper; cross-platform
(quadruped / Pi; ONNX disabled), Loihi and NAV2 claims to run or scope down; citations,
template leftovers, final figures, journal formatting.

---

## 2026-11-18: LN and PRvsL1 experiments
*Backfilled.* https://claude.ai/chat/fc0533c4-c942-4ef1-8ed5-14c2372793f7

**Done** First test of the manifest/hash tracking (7 project files found stale against the
manifest). Discussed LayerNorm and PR vs L1 runs.

**Files changed** Not recorded.

**Results** [your runs] `sub_ln none` performs about the same as `l2`, so LN is no longer
needed. Vishnu's explanation (LN stops a single input from driving the layer) mostly doesn't
hold: LN sees only the summed pre-activation, so one input's share survives it. Plausible real
benefits in the old setup: removing the common-mode drive of the one-hot gait input, gain
control over time, and better optimization (scale invariance). PR vs L1 results: not recorded.

---

## 2026-11-16: Finalizing leg grouped architecture
*Backfilled.* https://claude.ai/chat/ec78d104-0775-449f-91e1-36dd51203881

**Done**
- Reviewed `leg_grouped_timing_todo.md` (incl. your personal notes) against the code.
- Split the ~4000-line `train.py` into `train.py`, `visualize.py`, `inference.py`,
  `live_visualization.py`, `sweep.py` plus `submodules/` (folder renamed from `modules/`);
  `FILES.md` written.
- `timing_map` generalized so K timing units can feed one sub-network: `w1` became (G, K, Hg)
  (same init as the old (G, Hg) at K = 1; no checkpoint conversion, fixed 2026-12-15).
- Workflow: git hooks write `project_manifest.txt` on commit/checkout/merge/rewrite; DELIVERED
  records; project-instruction text for the hash check; notes.md (curated) / history.md (log)
  split agreed; "wrap up" defined.
- Explained the readout tau ceiling `P/2*pi` (corner frequency at the gait fundamental).

**Files changed** DELIVERED: .githooks/post-commit 5c56cfe0a2a1, .githooks/post-checkout f4fe2e8a52f4, .githooks/post-merge f4fe2e8a52f4, .githooks/post-rewrite f4fe2e8a52f4 (the split's code files: hashes not recorded)

**Decisions** Unifying the model builder (config -> model in training too) shelved.

**Open (test list from that chat)** Seed test (`--vary seed=1,2,3,4`); shorter `--tau_max` /
readout tau; L1 vs PR under `cpg_lif` at the same lambda; `--film_mode gamma_only`; 3-CPG ablation.

---

## 2026-11-10: Displaying alignment scores on timing plots
*Backfilled.* https://claude.ai/chat/42da5f39-226b-4622-a120-979a57eb47a0

**Done**
- Alignment scores (velocity, corner) shown per waveform on the timing alignment plots.
- `cpg_lif` made the default drive, with related changes.
- Reconstruction moved into the viz run: training step 6 only records the outcome; step 7 runs
  the viz pipeline with `recon=1`, and its RMSE is written to the config
  (`per_joint_rmse_deg`, `per_joint_rmse_ckpt`). `--dry_run` no longer makes recon plots.
- ONNX commented out everywhere (`--export_onnx` now an unknown flag).
- `sweep.py` reads the nested (gaits x joints) RMSE.

**Files changed** DELIVERED: train.py 6ddf26737d12, sweep.py 37be3483066a, submodules/train_pipeline.py 4583df9555e8, submodules/viz_pipeline.py 7ea617417522, submodules/training.py ad1f356e3ad9, submodules/train_args.py e131315ab00d, submodules/run_io.py f626b00a1ed6, submodules/plotting.py fc905c81eca8

---

## 2026-11-09: Evolutionary algorithms for neural network training
*Backfilled.* https://claude.ai/chat/b520947e-ff00-4c83-a87d-191837bc21e9

**Done** Researched whether CMA-ES, GAs or NEAT could fix the alignment problem (gradient
descent keeps well-placed spikes but cannot move badly placed ones). Also analyzed a readout-tau
sweep.

**Files changed** DELIVERED: inference.py 49a2794afce3 (attributed to this date by a later
DELIVERED search; the chat it came from is not certain)

**Results / reasoning**
- `tau_readout_max` is an init ceiling, not a cap: report learned readout taus next to the swept
  value; a hard clamp would need fallback "no clamp".
- Predicted: bump-like joints align better as readout tau falls; sinusoid-like joints may peak
  at an intermediate tau (spikes migrate to extremes); RMSE U-shaped (tau 2 ripples 63% at ISI 2).
- The inverse-filter "demand score" |velocity + position/tau| follows from an exact identity.
- Use 2-3 seeds at 5-6 tau values; classify joints by shape first.
- Conclusion on evolutionary training: not recorded.

---

## 2026-11-03: Organizing research work and note-taking across chats
*Backfilled.* https://claude.ai/chat/5d880c7d-a4d1-4988-b013-d3475ad35cce

Meta chat: staying on the university plan and working around static project files; decided
that splitting `train.py` into focused files is better (each chat needs fewer files). Led to
the 2026-11-16 split and the manifest workflow.

---

## 2026-10-22: Spiking neural networks for adaptive central pattern generators
*Backfilled.* https://claude.ai/chat/e18d75bd-5b2d-4fb8-a9ba-87482061e324

Literature survey: summary of Ponulak, Belter & Kasinski 2006 (two-level spiking CPG: rhythm
generator + pattern generator; only the output shape adapts); survey of spiking attention
(Spikformer, Spikingformer, SpikeGPT, SPARTA, SNN-DT, STMDP); nothing found using attention
inside a CPG / locomotion controller (shallow search). No code.

---

## 2026-09-15: Leg grouping architecture with timing layer
*Backfilled.* https://claude.ai/chat/cf6e1fb1-b075-4cc0-a3e4-31ea85b26695

**Done**
- Brought back leg grouping: CPG -> timing layer (n_legs or n_joints LIFs) -> G disconnected
  block-diagonal sub-SNNs with FiLM (the timing_grouped design).
- Found that FiLM on the timing layer cannot express a per-gait CPG->leg reassignment (one scale
  and shift cannot permute), hence a per-gait input matrix (`w_in_gait`).
- New PyTorch inference script (no ONNX) built on the shared `load_run`, with the servo wiring
  (`--servo_ids`) kept out of training; `SERVO_BASE` removed; quadruped and hexapod layouts.
- `publication_visualizations.py`: padded `metrics.csv` columns fixed; fails loudly when no
  series is found.

**Files changed** Pre-manifest; not recorded.

---

## 2026-08-24: Delta-based CPG output neurons for joint control
*Backfilled.* https://claude.ai/chat/b7010d8d-6631-43f9-a139-f422c1fe12ca

`train_deltas.py`: two output neurons per joint (increase / decrease) moving the angle by a
learnable delta per spike, from a start pose; 3x64 LIF hidden layers. Fixed the input
normalization: per-gait center, per-joint half-range (pooled centering had compressed and
offset each gait's swing, 2.94x resolution recovered in the synthetic check). Not continued
in the current code.

---

## 2026-08-06: Optimizing SNN training speed and data loading
*Backfilled.* https://claude.ai/chat/eade4a26-4890-41d3-b246-b04d0c7b9a60

The new stateful `train.py` was slow because it ran ~11x more sequential recurrent steps per
epoch at 1/16 the batch size, without `torch.compile`; the StreamSampler was not the cause.
Restructured `architecture_change_todo.md` into 11 numbered, prioritized items (incl. the then
broken `inference.py` and the parallel-scan idea).

---

## 2026-08-04: Stateful inference from stateless training
*Backfilled.* https://claude.ai/chat/daf1f515-a62b-4d4a-a3df-be718e7332a0

`stateful_snn.py` and `inference_snn_stateful.py`: run a stateless-trained `CPG_SNN` statefully
from `best_model.pt` (no ONNX), with a chunk-end parity dump (`--reset_every`, `--dump`)
comparing stateful against stateless outputs. Pre-dates the current stateful training.