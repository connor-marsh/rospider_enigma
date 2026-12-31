"""
Visualization flows and their shared command line: run_visualization (diagnostic
figures and alignment scores) and run_publication (paper figures). visualize.py
picks one; train.py calls run_visualization at the end of a run.

What is and is not recoverable
------------------------------
The TIMING layer is exact.  `TimingGroupedSNN_Legacy.timing_only` re-runs the real
`_timing` method, and `drive_spikes_only` the drive LIFs (NeuromodGroupedSNN, and the
legacy class under cpg_lif), so the rasters here are the same spikes the sub-networks
saw -- not a reconstruction.

The SUB-NETWORK hidden spikes are NOT recoverable from a checkpoint plus a
state trace, and this script does not pretend otherwise.  With the
subtractive reset (--hidden_reset subtract):

    mem_post = mem_pre - thresh * spk        spk = (mem_pre >= thresh)

a spiking unit lands at `mem_pre - thresh >= 0` and a silent unit lands at
`mem_pre < thresh`, and those ranges overlap -- given only `mem_post` the two
are indistinguishable.  With --hidden_reset zero (the default) a spiking unit
lands at exactly 0, which makes this far less ambiguous, though a unit that
was simply never driven also sits at 0.  Recovering them exactly needs either
the pre-reset value or a `record=` path added to the model's `forward`
(which is safe to add: the ONNX wrappers call `step`, not `forward`).  Until
then this script plots sub-network MEMBRANES, which are exact and carry most
of the same information, rather than inventing a raster.

`--arch dense` checkpoints have no timing layer; the script says so and emits
the CPG / gait-table / tau figures only.

Outputs (into --out_dir)
------------------------
    timing_alignment_<gait>.png   CPG raster + timing raster + per-leg GT/pred,
                                  shared time axis.  The main figure.  Under
                                  cpg_lif the second raster has one lane per
                                  sub-network (its drive LIF's spikes).
    phase_fold_<gait>.png         Same thing with time folded onto cycle phase:
                                  per-leg GT vs phase with that leg's timing
                                  neuron's phase histogram behind it.
    alignment_summary.png         |residual| heatmap, timing neuron vs leg, per
                                  gait, plus rate and concentration R.
    routing_matrices.png          Measured per-gait CPG->timing routing.
                                  --drive_source timing only.
    drive_gates.png               Per-gait CPG-channel selection, the counterpart
                                  figure for --drive_source cpg / cpg_lif. The
                                  drive is |s_gate|*||u|| under cpg and exact
                                  spike counts under cpg_lif (see --drive_metric).
                                  Exactly one of these two is produced.
    timing_rate_history.png       Per-timing-unit spk/cycle over training,
                                  one gait per line. --drive_source timing.
    drive_fanin_history.png       Channels carrying 90% of each
                                  sub-network's drive, over training.
                                  --drive_source cpg / cpg_lif counterpart.
    timing_alignment_by_joint.png Timing rasters regrouped by gait (rows) and joint
                                  (columns), one lane per leg, to compare a
                                  joint's timing across gaits.
    alignment_history.png         Velocity and corner alignment scores over
                                  training, per gait (timing and cpg_lif).
    tau_distributions.png         Learned time constants vs their init range
                                  and vs the CPG period.
    membranes_<gait>.png          Sub-network membrane traces (sampled units).
    timing_summary.json           Per-row phase / rate / alignment numbers,
                                  machine-readable.
    alignment_scores.csv          The velocity, corner and rate alignment scores
                                  alone, one row per (gait, row): easy to open or
                                  stack.

    A checkpoint other than best_model.pt (--ckpt epoch100.pt) writes into
    <run>/viz_<ckpt>/ and suffixes timing_summary / alignment_scores with its
    name, so nothing from best_model.pt is overwritten.  --scores_only skips every
    figure and every prediction and writes just the two data files.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .analysis import (
    _ALIGN_COR_TAU, _ALIGN_VEL_TAU, alignment_pair, alignment_rate, alignment_section,
    circ_diff, circular_stats, fundamental_phase, gt_degrees,
    predict_and_membranes, rate_context, timing_raster,
)
from .common import PROJECT_DIR, cfg_get, is_grouped, joint_type_names, out_path
from .cpg import replay_from_restart, restart_at_or_after, restart_at_or_before
from .data import (
    GAIT_FILES_BY_N, build_targets, default_leg_layout, load_gait_tables,
    upsample_gait_tables,
)
from .plotting import (
    PUB_RECON_GAITS, PUB_TRANSITION_SEQ, fig_reconstruction, fig_timing_alignment,
    fig_training_curves, fig_transitions, plot_alignment, plot_alignment_history,
    plot_alignment_summary, plot_drive_fanin_history, plot_drive_gates, plot_joint_gait_grid,
    plot_membranes, plot_phase_fold, plot_reconstruction, plot_routing,
    plot_taus, plot_timing_rate_history, plot_transition, publication_style,
    resolve_gaits, transition_schedule,
)
from .plotting_npj import (
    NPJ_FIG3A_CYCLES, NPJ_FIG3B_CYCLES, NPJ_FIG4_CYCLES, NPJ_FIG4_LEG, NPJ_FIG4B_SEG_CYCLES,
    NPJ_MIX_ALPHAS, NPJ_RMSE_CYCLES, NPJ_SETTLE_SWITCHES, NPJ_WARM_CYCLES, cycle_axis,
    fig_npj_gait_mix, fig_npj_mix_rmse, fig_npj_reconstruction, fig_npj_rmse_bars,
    fig_npj_settling, fig_npj_timing_alignment, fig_npj_timing_grouping, fig_npj_transitions,
    NPJ_SETTLE_HOLD_CYCLES, NPJ_SETTLE_TOL, npj_fig3a_legs, npj_gait_label, npj_style,
    settling_times, steady_level,
)
from .run_io import load_run


# ═══════════════════════════════════════════════════════════════════
# Visualization flows
# ═══════════════════════════════════════════════════════════════════

def _transition_seq(spec, names):
    """
    Parse --transition_seq into a list of gait indices, switched through in order.

    "all"                 every gait in the config's order (default)
    "tripod,ripple,0,3"   names or indices, comma-separated; repeats allowed
    """
    n = len(names)
    if spec == "all":
        out = list(range(n))
    else:
        out = []
        for tok in (t.strip() for t in spec.split(",")):
            if not tok:
                continue
            if tok.isdigit() and 0 <= int(tok) < n:
                out.append(int(tok))
            elif tok in names:
                out.append(names.index(tok))
            else:
                raise SystemExit(f"--transition_seq: unknown gait {tok!r}; "
                                 f"config has {names}")
    for k in range(1, len(out)):
        if out[k] == out[k - 1]:
            raise SystemExit(f"--transition_seq: {names[out[k]]} follows itself, "
                             f"which is not a switch")
    if len(out) < 2:
        raise SystemExit("--transition_seq needs at least two gaits")
    return out


def _build_parser():
    ap = argparse.ArgumentParser(
        description="Visualize a trained CPG-SNN run: diagnostic figures, or "
                    "publication figures with --publication.")
    ap.add_argument("--model_dir", type=str, default="",
                    help="Directory holding the checkpoint and config, "
                         "resolved as outputs/<model_dir>, or as "
                         "outputs/<phase>/<model_dir> if only that exists "
                         "(common.find_run_dir) — e.g. --model_dir test1 reads "
                         "outputs/6_neuromod_grouped/test1. Default '' means "
                         "outputs/ itself.")
    ap.add_argument("--ckpt",      type=str, default="best_model.pt",
                    help="Checkpoint in the run's model/ folder: best_model.pt "
                         "(default, lowest val loss) or a snapshot such as epoch100.pt "
                         "(--save_model_every); a wrong name lists the ones that "
                         "exist.")
    ap.add_argument("--cfg",       type=str, default="cpg_lif_snn_config.json")
    ap.add_argument("--out_dir",   type=str, default=None,
                    help="Where plots and timing_summary.json are written, resolved as "
                         "outputs/<out_dir>; default = the model dir itself, so "
                         "figures join that run's category folders (a non-best --ckpt "
                         "defaults to <model_dir>/viz_<ckpt>/).")
    ap.add_argument("--gaits_dir", type=str, default="../gaits",
                    help="Folder of {name}.csv gait tables, resolved as "
                         "this_file_dir/<gaits_dir> — same default as "
                         "train.py's --gaits_dir.")
    ap.add_argument("--drive_metric", type=str, default="auto",
                    choices=["auto", "product", "gain", "spikes"],
                    help="[--drive_source cpg / cpg_lif] Which drive representation "
                         "figures and printouts use. 'auto' (default) follows the "
                         "checkpoint: 'product' (|s_gate|*||u||, with fanin90) under "
                         "cpg, 'spikes' (exact per-unit spike counts) under cpg_lif. "
                         "'gain' plots |s_gate|, the penalized quantity under cpg_lif "
                         "but MEANINGLESS under cpg, where u can rescale it freely.")
    ap.add_argument("--gaits",     type=str, nargs="*", default=None,
                    help="Gait names to plot (default: all in the config).")
    ap.add_argument("--timing", type=int, default=1,
                    help="1 = the timing-layer probes: per-gait timing figures, "
                         "cross-gait figures, taus, timing_summary*.json and "
                         "alignment_scores*.csv. 0 = skip them all (much faster "
                         "with --recon/--transitions only).")
    ap.add_argument("--recon", type=int, default=1,
                    help="1 = also write recon_<gait>.png and rmse_heatmap.png "
                         "(also how an already-trained checkpoint gets re-plotted "
                         "with a different --recon_cycles). train.py's end-of-run "
                         "call makes them here too.")
    ap.add_argument("--transitions", type=int, default=1,
                    help="1 = also write transitions.png and, for neuromod "
                         "architectures, transitions_continuous.png.")
    ap.add_argument("--recon_cycles", type=float, default=4.0,
                    help="CPG cycles per reconstruction plot. In cycles rather "
                         "than timesteps so the plot stays readable whether "
                         "the period is 352 (real CPG) or 120 (--fake_cpg).")
    ap.add_argument("--transition_seq", type=str, default="all",
                    help="Gaits switched through in transitions.png, in order: "
                         "'all' (the config's order) or names/indices, "
                         "comma-separated ('tripod,ripple,0').")
    ap.add_argument("--transition_min_cycles", type=float, default=1.5,
                    help="Shortest segment between switches, in cycles: the "
                         "settling time each switch gets.")
    ap.add_argument("--transition_max_cycles", type=float, default=3.0,
                    help="Longest segment. Lengths are uniform in [min, max]; a "
                         "range of at least one cycle spreads switches over "
                         "every phase.")
    ap.add_argument("--transition_seed", type=int, default=0,
                    help="Seed for the segment lengths.")
    ap.add_argument("--transition_ramp_cycles", type=float, default=0.5,
                    help="Also write transitions_continuous.png: the same switches, "
                         "but the gait vector ramps linearly to the new gait over "
                         "this many cycles (and the targets blend the same way). "
                         "Must be < --transition_min_cycles. 0 = skip. Neuromod "
                         "architectures only (float gait vectors).")
    ap.add_argument("--n_cycles",   type=float, default=3.0,
                    help="Gait cycles shown on the time-axis figures.")
    ap.add_argument("--warm_cycles", type=float, default=4.0,
                    help="Cycles of free-run discarded before recording, so "
                         "the plots show settled behavior rather than the "
                         "zero-state transient.")
    ap.add_argument("--fold_cycles", type=float, default=40.0,
                    help="Cycles accumulated for the phase-fold histograms "
                         "and the alignment statistics. More is better here — "
                         "it only costs CPU and it tightens R.")
    ap.add_argument("--scores_only", action="store_true",
                    help="Compute ONLY the alignment scores and the per-row timing "
                         "summary: replays the CPG and the spike trains the scores "
                         "need, skipping predictions, membranes, figures and the "
                         "reconstruction. Writes timing_summary*.json and "
                         "alignment_scores*.csv.")
    ap.add_argument("--align_vel_tau", type=float, default=_ALIGN_VEL_TAU,
                    help="Credit horizon (steps) of the VELOCITY alignment "
                         "score. Default matches train.py's.")
    ap.add_argument("--align_cor_tau", type=float, default=_ALIGN_COR_TAU,
                    help="Credit horizon (steps) of the CORNER alignment "
                         "score. Default matches train.py's.")
    ap.add_argument("--no_pred",    action="store_true",
                    help="Skip the model forward pass (CPG + GT + timing only).")
    ap.add_argument("--no_membranes", action="store_true")
    ap.add_argument("--dpi",  type=int, default=140)
    ap.add_argument("--seed", type=int, default=0)
    # ── publication mode ──
    ap.add_argument("--publication", action="store_true",
                    help="Make the publication figures instead of the diagnostic ones: vector "
                         "PDF, larger type and paper layouts, written to <out_dir>/publication/. "
                         "Uses the --pub_* options, --n_steps and --font_scale below.")
    ap.add_argument("--n_steps", type=int, default=6000,
                    help="CPG steps to replay. Must cover the longest figure: "
                         "the transition sequence needs "
                         "(gaits x cycles_per_gait + warm) cycles.")
    ap.add_argument("--font_scale", type=float, default=1.0,
                    help="Multiplies every font size. Raise for a figure that "
                         "will be printed small.")
    ap.add_argument("--pub_cycles", type=float, default=3.0,
                    help="CPG cycles per panel in the reconstruction and "
                         "timing-alignment figures.")
    ap.add_argument("--pub_cycles_per_gait", type=float, default=2.0,
                    help="Cycles held per gait in the transition figure; with "
                         "6 gaits this gives a 12-cycle axis and 5 switches.")
    ap.add_argument("--pub_recon_gaits", type=str,
                    default=",".join(PUB_RECON_GAITS),
                    help="Columns of the reconstruction figure, in order; also the "
                         "gaits of NPJ Figure 4a, top to bottom.")
    ap.add_argument("--pub_transition_seq", type=str,
                    default=",".join(PUB_TRANSITION_SEQ),
                    help="Gait order for the transition figure and NPJ Figure 4b.")
    ap.add_argument("--pub_mix_gaits", type=str, default="tripod,tripod_left",
                    help="The two gaits A,B blended in NPJ Figure 4c: gait vector "
                         "(1 - alpha) * A + alpha * B.")
    ap.add_argument("--pub_mix_alpha", type=float, default=0.5,
                    help="The blend weight of NPJ Figure 4c's middle axes (its top and "
                         "bottom axes are alpha 0 and 1).")
    ap.add_argument("--pub_align_gaits", type=str, default="tripod",
                    help="One timing-alignment figure per gait listed: the older "
                         "publication timing_alignment_<gait> figures and the NPJ "
                         "Figure 3a, npj/npj_fig3a_timing_alignment_<gait>.")
    ap.add_argument("--pub_group_gaits", type=str, default="tripod,ripple",
                    help="Gaits of the NPJ Figure 3b timing-grouping panel "
                         "(npj/npj_fig3b_timing_grouping_<gaits>), stacked top to bottom "
                         "in the order given.")
    return ap


def default_args(**overrides):
    """The CLI defaults as a plain namespace, so train.py can call run_visualization
    without argparse.
    """
    a = _build_parser().parse_args([])
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def run_visualization(model_dir, out_dir=None, args=None):
    """Everything the CLI does, callable directly. `out_dir=None` means the run directory
    itself (what train.py passes too): figures land in that run's category folders (see
    OUT_ROUTES in submodules/common.py). The checkpoint and config are re-read from disk rather than
    taking a live model, which doubles as an end-of-run check that the saved artifacts load
    and run. Returns the (gaits, joints) reconstruction RMSE in degrees, or None under
    --recon 0, so train.py can record it in the run config.
    """
    args = args if args is not None else default_args()
    model_dir = Path(model_dir)
    # Default is the run directory ITSELF (out_path routes each figure into its category folder, so a
    # subfolder would only bury them), so standalone and train.py-called runs write to the same place.
    # A checkpoint other than best_model.pt must never overwrite what train.py wrote for it, so unless
    # --out_dir is given it goes to viz_<checkpoint>/ and the two data files carry the checkpoint name.
    ckpt_stem = Path(args.ckpt).stem
    is_best = (Path(args.ckpt).name == "best_model.pt")
    data_sfx = "" if is_best else f"_{ckpt_stem}"
    if out_dir is None:
        out_dir = (Path(model_dir) if is_best
                   else Path(model_dir) / f"viz_{ckpt_stem}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.scores_only:
        # Everything the scores do not need, off: predictions are the one expensive step (a network
        # forward per gait) and nothing in the scores reads them.
        args.no_pred = True
        args.no_membranes = True
        args.recon = 0
        args.transitions = 0
        if not args.timing:
            raise SystemExit("--scores_only computes timing scores; it cannot be "
                             "combined with --timing 0.")
        print("  --scores_only: skipping predictions, membranes, figures and "
              "the reconstruction.")
    if not is_best:
        print(f"  checkpoint {args.ckpt}: writing to {out_dir} "
              f"(data files suffixed '{data_sfx}')")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\nModel  : {model_dir}\nOutput : "
          f"{out_dir.resolve()}\n")

    # ── 1. load ─────────────────────────────────────────────────
    print("[1/5] Loading checkpoint + config ...")
    cfg, model, arch = load_run(model_dir, args.ckpt, args.cfg, device)

    gait_files = cfg_get(cfg, "gait_files")
    if gait_files is None:
        # Older config without "gait_files": assume the standard set for its species, as train.py's own
        # fallback does when --gaits isn't given.
        n_cpg = int(cfg_get(cfg, "n_cpg_neurons", 4))
        gait_files = GAIT_FILES_BY_N.get(n_cpg)
        if gait_files is None:
            raise ValueError(
                f"Config has no 'gait_files' and n_cpg_neurons={n_cpg} has "
                f"no standard gait set (know {sorted(GAIT_FILES_BY_N)}).")
        print(f"  NOTE: config has no 'gait_files' key — assuming the "
              f"standard n_cpg_neurons={n_cpg} set: {gait_files}")
    # Relative to THIS file, not model_dir, so it resolves the same from the CLI or from train.py.
    gaits_dir = Path(PROJECT_DIR,
                     args.gaits_dir)
    # Anatomical leg layout for the timing-alignment grid; falls back to the network's own grouping for
    # configs predating leg_cols (exact whenever n_timing == n_legs, the only case then).
    cfg_leg_cols = cfg_get(cfg, "leg_cols")

    gait_tables_orig, all_names = load_gait_tables(gait_files, gaits_dir)
    print(f"  Loaded {len(all_names)} gait CSV(s) from {gaits_dir.resolve()}: "
          f"{all_names}")
    # Fallbacks for configs without leg_cols: the network's grouping when it has one (DenseSNN has no
    # group_cols), otherwise the layout rule training uses.
    _mgroups = getattr(model, "group_cols", None)
    if cfg_leg_cols:
        leg_cols = [list(c) for c in cfg_leg_cols]
    elif _mgroups is not None:
        leg_cols = [list(c) for c in _mgroups]
    else:
        leg_cols = [list(c) for c in default_leg_layout(
            int(cfg_get(cfg, "n_cpg_neurons", 0) or 0),
            int(gait_tables_orig[0].shape[1]))[1]]
    print(f"  Alignment grid: {len(leg_cols)} legs x {len(leg_cols[0])} "
          f"joints/leg"
          + ("" if cfg_leg_cols else "  (leg_cols absent from config — "
                                     "using the network grouping)"))

    # ── timing units vs sub-networks ─────────────────────────────
    # Two different counts (--timing_shape vs --decoder_shape); conflating them breaks per-timing-unit
    # loops (at per_joint timing + per_leg decoders that is 18 lookups into a 6-entry list).
    #   group_cols[g]  : output columns sub-network g EMITS
    #   timing_cols[t] : output columns timing unit t is RESPONSIBLE FOR (what its phase should align to)
    #   timing_map[g]  : which timing units feed sub-network g
    # timing_cols falls back to group_cols for configs predating --timing_shape (one unit per
    # sub-network). group_cols is empty under --arch dense, which has no sub-networks and never reads these.
    group_cols  = [list(g) for g in (_mgroups or [])]
    cfg_tcols   = cfg_get(cfg, "timing_cols")
    timing_cols = ([list(c) for c in cfg_tcols] if cfg_tcols
                   else [list(g) for g in group_cols])
    timing_map  = cfg_get(cfg, "timing_map")
    if is_grouped(arch) and not getattr(model, "uses_timing", True):
        # neuromod_grouped, or cpg / cpg_lif: no learned CPG->timing router. n_timing is the CPG
        # channel count there, and the config's timing_cols (from --timing_shape) is recorded but
        # unused, so comparing the two is meaningless; with --n_cpg_neurons 18 and per_joint they
        # only matched by coincidence.
        if arch == "neuromod_grouped":
            print(f"  Structure: {model.n_neurons} CPG channel(s) -> timing layer of "
                  f"{len(group_cols)} x {model.n_neurons} drive LIFs -> {len(group_cols)} "
                  f"sub-network(s) ({cfg_get(cfg, 'decoder_shape', 'per_leg')})")
        else:
            print(f"  Structure: no timing layer (--drive_source "
                  f"{cfg_get(cfg, 'drive_source', 'cpg')}): {model.n_neurons} CPG channel(s) -> "
                  f"{len(group_cols)} sub-network(s) ({cfg_get(cfg, 'decoder_shape', 'per_leg')})")
    elif is_grouped(arch):
        n_t = int(getattr(model, "n_timing", len(timing_cols)))
        if len(timing_cols) != n_t:
            raise ValueError(
                f"timing_cols has {len(timing_cols)} entries but the model "
                f"has {n_t} timing units. The config's timing_cols and "
                f"checkpoint disagree — treat every figure as suspect.")
        print(f"  Structure: {n_t} timing unit(s) "
              f"({cfg_get(cfg, 'timing_shape', 'per_leg')}) -> "
              f"{len(group_cols)} sub-network(s) "
              f"({cfg_get(cfg, 'decoder_shape', 'per_leg')}), fan-in K="
              f"{len(timing_map[0]) if timing_map else 1}"
              + ("" if cfg_tcols else "  (timing_cols absent from config — "
                                      "assuming one unit per sub-network)"))

    tgt_range  = (float(cfg_get(cfg, "global_min", -124.0)),
                  float(cfg_get(cfg, "global_max", 124.0)))
    phase_zero = float(cfg_get(cfg, "phase_zero", 0.0))
    target_rows = int(cfg_get(cfg, "target_rows",
                              max(t.shape[0] for t in gait_tables_orig)))
    gait_tables, _ = upsample_gait_tables(gait_tables_orig, all_names,
                                          target_rows, verbose=False)

    if args.gaits:
        unknown = [g for g in args.gaits if g not in all_names]
        if unknown:
            raise SystemExit(f"Unknown gait(s) {unknown}; config has {all_names}")
        sel = [(all_names.index(g), g) for g in args.gaits]
    else:
        sel = list(enumerate(all_names))

    if not is_grouped(arch):
        print(f"\n  arch={arch} has NO timing layer: emitting the CPG, gait-table and "
              f"tau figures only (timing_summary / alignment_scores are written with "
              f"no rows).")

    # ── 2. replay CPG ───────────────────────────────────────────
    print("\n[2/5] Replaying the CPG from config ...")
    period_hint = float(cfg_get(cfg, "cpg_period_steps", 254.0))
    n_steps = int(max(args.fold_cycles, args.n_cycles + args.warm_cycles)
                  * period_hint) + 400
    # Cropped so step 0 is a gait-table restart (every gait at row 0). Every window below starts on
    # one: a whole number of periods from step 0, or snapped with restart_at_or_after/_before.
    spikes, onsets, period, phase, burst_thr, restarts = replay_from_restart(
        cfg, n_steps, phase_zero)
    print(f"  measured period = {period:.1f} steps  "
          f"(config said {period_hint:.1f})  burst ISI thr = {burst_thr:.1f}")
    if abs(period - period_hint) > 0.05 * period_hint:
        print("  WARNING: replayed period differs from the config by >5%. "
              "The CPG parameters in the config may not match the run.")

    # The warm-up ends, and the time-axis window starts, on a table restart, so cycle boundaries land
    # cleanly; the membrane traces (recorded from `warm`) start there too.
    warm = restart_at_or_after(restarts, int(args.warm_cycles * period))
    t_lo = warm
    t_hi = int(min(len(spikes), t_lo + args.n_cycles * period))

    # ── 2b. reconstruction + transitions ────────────────────────
    # Before the timing probes so --timing 0 can stop right after. The figures train.py makes at
    # the end of a run, regenerated so an already-trained model can be re-plotted (the only way to
    # apply a new --recon_cycles to an old checkpoint). targets/valid come from
    # data.build_targets, so they are built exactly as in training.
    rmse = None
    if args.recon or args.transitions:
        print(f"\n[2b/5] " + " & ".join(
            n for n, on in (("Reconstruction", args.recon),
                            ("transitions", args.transitions)) if on)
              + (f" ({args.recon_cycles:g} cycles per plot)" if args.recon else "")
              + " ...")
        targets, valid, _ = build_targets(phase, gait_tables, phase_zero)
        n_joints = int(cfg_get(cfg, "n_joints", gait_tables[0].shape[1]))
        T_all = spikes.shape[0]
        # Mirrors main(): evaluate clear of the train/val split and of the
        # first burst onset.
        t_split = int(T_all * (1.0 - float(cfg_get(cfg, "val_frac", 0.15))))
        t_eval  = max(t_split + 800, int(onsets[0]) + 800)
        if t_eval + int(2.5 * args.recon_cycles * period) > T_all:
            t_eval = max(int(onsets[0]) + 800,
                         T_all - int(2.5 * args.recon_cycles * period))
        # Start on a table restart; earlier, not later, so the window still fits.
        t_eval = restart_at_or_before(restarts, t_eval)
        need = int(2.5 * args.recon_cycles * period)
        print(f"  t_eval={t_eval} of {T_all} steps "
              f"(t_split={t_split}, first onset={int(onsets[0])}, "
              f"window needs {need})")
        if args.recon and t_eval + need > T_all:
            # Better a loud warning than plots that quietly run off the end of the replay (--n_steps lengthens
            # it; --recon_cycles shortens the window).
            print(f"  WARNING: the replayed CPG is too short for "
                  f"{args.recon_cycles:g} cycles at period {period:.0f} — "
                  f"need {t_eval + need} steps, have {T_all}. Plots will be "
                  f"truncated. Raise --n_steps or lower --recon_cycles.")

        if args.recon:
            rmse = plot_reconstruction(model, spikes, targets, valid, device,
                                out_dir, tgt_range, t0=t_eval,
                                gait_names=all_names, leg_cols=leg_cols,
                                n_joints=n_joints, period=period,
                                n_cycles=args.recon_cycles)

    if args.transitions:
        seq = _transition_seq(args.transition_seq, all_names)
        print(f"  transitions: " + " -> ".join(all_names[g] for g in seq))
        # Same schedule plot_transition draws (same seed), to place its window: start at
        # t_eval if it fits before the last valid step, else as late as fits.
        n_tr = int(transition_schedule(len(seq), period, args.transition_min_cycles,
                                       args.transition_max_cycles,
                                       args.transition_seed).sum())
        last_valid = int(np.flatnonzero(valid)[-1]) + 1
        warm_tr = int(round(period))
        # On a table restart, as late as t_eval and still fitting (the switches after it are random).
        lim = min(t_eval, last_valid - n_tr)
        t_tr = (restart_at_or_before(restarts, lim) if lim >= warm_tr
                else restart_at_or_after(restarts, warm_tr))
        if t_tr < warm_tr:
            t_tr = restart_at_or_after(restarts, warm_tr)
        if t_tr + n_tr > last_valid:
            print(f"  WARNING: the transition sequence needs {n_tr} steps plus a "
                  f"one-cycle warm-up; the replay is too short. Raise --n_steps or "
                  f"use fewer gaits / shorter segments.")
        ramps = [0.0]
        if args.transition_ramp_cycles > 0:
            if "neuromod" in arch:
                ramps.append(args.transition_ramp_cycles)
            else:
                print(f"  transitions_continuous.png skipped: {arch} takes gait "
                      f"indices, not float gait vectors.")
        for ramp in ramps:
            plot_transition(model, spikes, targets, valid, device, out_dir, tgt_range,
                            t0=t_tr, gait_names=all_names,
                            leg_cols=leg_cols, seq=seq, period=period,
                            min_cycles=args.transition_min_cycles,
                            max_cycles=args.transition_max_cycles,
                            warm_cycles=1.0, seed=args.transition_seed,
                            ramp_cycles=ramp)

    if not args.timing:
        print(f"\n  --timing 0: skipping the timing probes, cross-gait figures and "
              f"timing_summary/alignment_scores.\n\nDone — {out_dir.resolve()}")
        return rmse

    # ── 3. per-gait probes + figures ────────────────────────────
    print("\n[3/5] Per-gait figures ...")
    # Computed once before the loop: drive_strength returns all gaits at once and is a pure parameter
    # read. None under --drive_source timing.
    drive_all, drive_spk_all, drive_metric = None, None, "product"
    if is_grouped(arch) and not getattr(model, "uses_timing", True):
        is_lif = bool(getattr(model, "drive_lif", False))
        drive_metric = (("spikes" if is_lif else "product")
                        if args.drive_metric == "auto" else args.drive_metric)
        if drive_metric == "spikes" and not is_lif:
            raise SystemExit(
                "--drive_metric spikes needs --drive_source cpg_lif; this "
                "checkpoint has no drive LIF layer to count spikes from.")
        print(f"  drive metric: {drive_metric}"
              + ("  (|s_gate|*||u||, fanin90 by a 90% cutoff)"
                 if drive_metric == "product" else
                 "  (exact per-unit spike counts, no cutoff)"
                 if drive_metric == "spikes" else
                 "  (|s_gate| alone -- the penaliized quantity under cpg_lif)"))

        if drive_metric == "spikes":
            # Shares come from SPIKE COUNTS (cpg_lif): "channel c delivers nothing" is the exact statement
            # "unit (g,c) emitted zero spikes". The WHOLE replay, not a fixed prefix: the window must cover
            # [t_lo, t_hi) (a spikes[:6*period] prefix left the last plotted period blank at the defaults), and
            # replaying everything gives the LIF its real membrane state at t_lo.
            L = spikes.shape[0]
            xs = torch.as_tensor(spikes[:L], dtype=torch.float32,
                                 device=device).unsqueeze(1)
            cnts, trains = [], []
            for gi in range(len(all_names)):
                gt = torch.full((L, 1), gi, dtype=torch.long, device=device)
                sp = model.drive_spikes_only(xs, gt)         # (L,1,G,C)
                tr = sp[:, 0].cpu().numpy()                  # (L,G,C)
                trains.append(tr)
                # Counted over the plotted window only, so the shares that pick and shade the rugs describe the
                # steps drawn.
                cnts.append(tr[t_lo:t_hi].sum(axis=0))
            D = np.stack(cnts).astype(np.float64)            # (n_gaits,G,C)
            drive_spk_all = trains
        elif drive_metric == "gain":
            # An nn.Embedding under timing_grouped, a (max_gaits, G, C) Parameter under neuromod_grouped.
            W = getattr(model.s_gate, "weight", model.s_gate).detach()[:len(all_names)]
            D = W.abs().reshape(len(all_names), model.G,
                                model.n_neurons).cpu().numpy()
        else:
            D = model.drive_strength().detach().cpu().numpy()
        drive_all = D / np.maximum(D.sum(axis=2, keepdims=True), 1e-12)

    summary, plotted = {}, []
    align_rows = []
    by_joint = {}             # gait -> (row trains over the plotted window, cols per row)
    for gi, gname in sel:
        print(f"  {gname}:")
        gt = gt_degrees(gait_tables, phase, gi, phase_zero)

        pred, mems = None, []
        if not args.no_pred:
            # Only free-run as far as the plotted window: the phase-fold statistics need timing spikes
            # (cheap), not predictions.
            p, mems = predict_and_membranes(
                model, spikes[:t_hi], gi, device, warm, tgt_range,
                keep_membranes=not args.no_membranes)
            pred = np.full(gt.shape, np.nan, dtype=np.float64)
            pred[warm:warm + len(p)] = p
            rmse = np.sqrt(np.nanmean(
                (pred[t_lo:t_hi] - gt[t_lo:t_hi]) ** 2, axis=0))
            print(f"    per-column RMSE (°): " +
                  "  ".join(f"c{c}={rmse[c]:.2f}" for c in range(len(rmse))))

        # Membranes are not timing-specific (every arch has them), so this runs before the timing-only bail.
        if mems and not args.no_membranes:
            plot_membranes(mems, [n.replace("_in", "")
                                  for n in model.state_names_in],
                           gname, out_dir, args.dpi, seed=args.seed)

        if not is_grouped(arch):
            continue

        # G here is the TIMING-unit count (raster lanes); everything below indexes timing_cols, which is
        # this long by construction.
        tspk = timing_raster(model, spikes, gi, device)
        G    = tspk.shape[1]

        # cpg / cpg_lif: a panel belongs to a SUB-NETWORK fed by a weighted mix of CPG channels, so the row
        # map becomes group_cols and the per-panel overlay becomes that sub-network's drive shares
        # (otherwise channel N would be paired with sub-network N, which only type-checks because n_cpg
        # happens to equal G).
        if drive_all is not None:
            rows_map = group_cols
            d_share  = drive_all[gi] if gi < len(drive_all) else None
        else:
            rows_map, d_share = timing_cols, None

        # Under cpg_lif the rug must show the DRIVE LIF's spikes, not the raw CPG channel's (the unit thins
        # and delays its burst). tspk_g is (L, G, C) there, (L, lanes) otherwise.
        tspk_g = tspk
        if drive_spk_all is not None and gi < len(drive_spk_all):
            tr = drive_spk_all[gi]                            # (Ld, G, C)
            Ld = min(tr.shape[0], tspk.shape[0])
            tspk_g = np.zeros((tspk.shape[0],) + tr.shape[1:], dtype=tr.dtype)
            tspk_g[:Ld] = tr[:Ld]

        # frac=None under the spikes metric: draw every channel that fires, not a 90% subset.
        d_frac = None if drive_metric == "spikes" else 0.90

        # statistics over the full fold window
        ok    = np.isfinite(phase)
        ncyc  = max(np.isfinite(phase).sum() / period, 1e-9)
        tbl   = gait_tables[gi]
        x_tbl = ((np.arange(tbl.shape[0]) / tbl.shape[0]) - phase_zero) % 1.0
        order = np.argsort(x_tbl)
        rows  = []
        # Under cpg_lif the per-row train is the COLLAPSED one, the OR over the sub-network's C drive units:
        # valid because the units are mutually exclusive (one channel each, zero reset, CPG channels never
        # coincide), and it is exactly the input-event train the sub-network receives (comparable to the
        # old timing layer's spk/cyc).
        coll = None
        if tspk_g.ndim == 3:
            coll = (tspk_g.sum(axis=2) > 0).astype(np.float32)   # (L, G)
            if float(tspk_g.sum(axis=2).max()) > 1.0 + 1e-6:
                print("    WARNING drive units of one sub-network fired on "
                      "the same timestep; the collapsed train is not valid "
                      "(needs zero reset).")
        # One input train per row, by mode: cpg_lif = the collapsed drive-LIF train; cpg = the CPG channels
        # weighted by that sub-network's drive share (not raw channel j); timing = the unit's own spikes.
        # Target columns come from rows_map (group_cols under the cpg modes), not timing_cols: they coincide
        # only at per_joint.
        is_drive = drive_all is not None
        if coll is not None:
            row_trains = coll                                    # (L, G)
        elif is_drive and d_share is not None:
            row_trains = tspk @ d_share.T                        # (L, G)
        else:
            row_trains = tspk                                    # (L, T)
        n_row = row_trains.shape[1]
        cols_of = rows_map if is_drive else timing_cols
        un = "g" if is_drive else "T"
        # Alignment is scored over the plotted window [t_lo, t_hi): whole cycles of one gait (the score's
        # circular wrap needs that), past warm-up.
        aw = slice(t_lo, t_hi)
        ph_w = np.asarray(phase[aw], dtype=np.float64)
        # The rate score needs drive-LIF spike counts per CPG burst, so it exists only when the row
        # train is the collapsed drive-LIF train (cpg_lif / neuromod_grouped); n/a otherwise.
        rate_ctx = (rate_context(spikes[aw], model.tau_drive,
                                 float(getattr(model, "thresh", 1.0)))
                    if coll is not None else None)
        vel_l, cor_l, rate_l = [], [], []
        for j in range(n_row):
            tr_j = row_trains[:, j]
            m = (tr_j > 0) & ok
            mu, R_ = circular_stats(phase[m], tr_j[m])
            f_ph   = fundamental_phase(tbl[order, cols_of[j][0]])
            res    = circ_diff(mu, f_ph)
            feeds  = ([g for g, mm in enumerate(timing_map) if j in mm]
                      if (timing_map and not is_drive) else [j])
            # Both scores take derivatives from the SMOOTH table at the exact phase (joint_demand), never from
            # `gt`, a staircase lookup that would make the corner score noise.
            a_vel, a_cor = alignment_pair(
                tr_j[aw], gait_tables[gi], cols_of[j], ph_w, phase_zero,
                ok[aw], args.align_vel_tau, args.align_cor_tau)
            a_rate, rate_ph = alignment_rate(
                tr_j[aw], gait_tables[gi], cols_of[j], ph_w, phase_zero, rate_ctx,
                ok[aw], detail=True)
            vel_l.append(a_vel); cor_l.append(a_cor); rate_l.append(a_rate)
            rows.append({
                "timing_neuron":   j,
                "row_kind":        "sub_network" if is_drive else "timing_unit",
                "cols":            list(cols_of[j]),
                "feeds_subnets":   feeds,
                "rate_per_cycle":  float(tr_j.sum() / ncyc),
                "mean_phase":      None if not np.isfinite(mu) else float(mu),
                "R":               float(R_),
                "leg_fundamental_phase": None if not np.isfinite(f_ph) else float(f_ph),
                "residual_cycles": None if not np.isfinite(res) else float(res),
                "residual_steps":  None if not np.isfinite(res) else float(res * period),
                "alignment_velocity": None if not np.isfinite(a_vel) else float(a_vel),
                "alignment_corner":   None if not np.isfinite(a_cor) else float(a_cor),
                "alignment_rate":     None if not np.isfinite(a_rate) else float(a_rate),
                "rate_phases":     rate_ph,
                "dead":            bool(tr_j.sum() == 0),
            })
            tag = "  <-- DEAD" if rows[-1]["dead"] else ""
            print(f"    {un}{j} (cols {list(cols_of[j])}): "
                  f"rate={rows[-1]['rate_per_cycle']:6.2f}/cyc  "
                  f"phase={mu:.3f}  R={R_:.2f}  "
                  f"residual={res:+.3f} cyc ({res * period:+.0f} steps){tag}")
        # Drawn AFTER scoring so each waveform panel can show its scores. Per panel: the owning row's
        # train scored against that one column's demand, plus the row's own score (over all its
        # columns, as reported above) for rows covering several columns. cols_of is rows_map here,
        # the same row -> columns map plot_alignment uses to find a panel's owner.
        if not args.scores_only:
            col_scores = {}
            for j in range(n_row):
                for c in cols_of[j]:
                    cv, cc = alignment_pair(
                        row_trains[aw, j], gait_tables[gi], [c], ph_w,
                        phase_zero, ok[aw], args.align_vel_tau,
                        args.align_cor_tau)
                    col_scores[c] = (cv, cc, vel_l[j], cor_l[j],
                                     len(cols_of[j]))
            plot_alignment(spikes, tspk_g, gt, pred, phase, onsets, period,
                           burst_thr, rows_map, leg_cols, gname, out_dir,
                           args.dpi, t_lo, t_hi, drive_share=d_share,
                           drive_frac=d_frac, col_scores=col_scores)
            plot_phase_fold(tspk_g, phase, gait_tables, gi, rows_map, gname,
                            phase_zero, out_dir, args.dpi,
                            drive_share=d_share, drive_frac=d_frac)

        # Collected, printed once in an ALIGNMENT section after every gait.
        align_rows.append((gname, vel_l, cor_l, rate_l))
        by_joint[gname] = (np.asarray(row_trains[aw], dtype=float), [list(c) for c in cols_of])
        summary[gname] = rows
        plotted.append(gname)

    # ── alignment section: once, after every gait, grouped by statistic ──
    if align_rows:
        print()
        for ln in alignment_section(align_rows, indent="  "):
            print(ln)

    # ── 4. cross-gait figures ───────────────────────────────────
    routing = drive_gates = None
    if not args.scores_only:
        print("\n[4/5] Cross-gait figures ...")
    if is_grouped(arch) and summary and not args.scores_only:
        plot_joint_gait_grid(by_joint, leg_cols, period, out_dir, args.dpi)
        # Column count from the summary's own rows: timing units, or sub-networks under the cpg
        # modes (model.n_timing is the CPG channel count there, which dropped sub-networks).
        plot_alignment_summary(summary, plotted, len(summary[plotted[0]]),
                               out_dir, args.dpi)
        routing = plot_routing(model, all_names, device, period,
                               out_dir, args.dpi)
        # Mutually exclusive with plot_routing: each returns None in the
        # other's mode, so exactly one of the two figures is produced.
        drive_gates = plot_drive_gates(
            model, plotted, leg_cols, out_dir, args.dpi,
            gait_idx=[i for i, _ in sel], drive_all=drive_all,
            metric=drive_metric, report_ctx=(spikes, device, period))
        metrics_csv = model_dir / "metrics.csv"
        if metrics_csv.exists():
            # Which per-unit history exists depends on the drive mode; each plotter no-ops with a printed note
            # if its columns are absent, so calling both is safe.
            if getattr(model, "uses_timing", True):
                plot_timing_rate_history(metrics_csv, timing_cols, leg_cols,
                                         plotted, out_dir, args.dpi)
            else:
                plot_drive_fanin_history(metrics_csv, group_cols, leg_cols,
                                         plotted, out_dir, args.dpi)
            # Penalty-ramp strip: hold defaults to 0 for configs predating --lambda_hold.
            warm_ep = cfg_get(cfg, "lambda_warmup")
            ramp = (float(cfg_get(cfg, "lambda_hold", 0)), float(warm_ep)) if warm_ep else None
            plot_alignment_history(metrics_csv, plotted, out_dir, args.dpi, ramp)
        else:
            print(f"  [unit history] {metrics_csv} not found, skipping")
    if not args.scores_only:
        plot_taus(model, period, cfg, out_dir, args.dpi)

    # ── 5. dump ─────────────────────────────────────────────────
    print(f"\n[5/5] Writing timing_summary{data_sfx}.json and "
          f"alignment_scores{data_sfx}.csv ...")
    blob = {
        "source": {"model_dir": str(model_dir), "ckpt": args.ckpt,
                   "cfg": args.cfg, "arch": arch},
        "cpg": {"period_measured": float(period),
                "period_from_config": period_hint,
                "burst_isi_threshold": float(burst_thr),
                "n_steps": int(n_steps), "warm_steps": int(warm)},
        "window": {"t_lo": int(t_lo), "t_hi": int(t_hi)},
        "alignment": summary,
        "learned_routing_argmax": routing,
        # Populated only under cpg / cpg_lif; None otherwise.
        "drive_gates": drive_gates,
        "alignment_score_note": (
            "alignment_velocity / alignment_corner: how well the row's input "
            "spikes coincide with the joint's speed |dtheta/dt| / curvature "
            "|dtheta^2/dt^2|, both taken from the SMOOTH gait table at each "
            "step's exact phase (not the staircase per-step target). Per "
            "step, the demand at that step, or decayed credit for higher "
            "demand shortly AHEAD (horizons in alignment_horizons), never "
            "for demand behind it; averaged over the spikes and "
            "chance-anchored: 0 = random placement, 1 = every spike at the "
            "peak, <0 = spikes where demand is low (not bounded at -1; only "
            "compare positive values across joints). alignment_rate: per CPG "
            "phase (a burst's onset to the next burst onset), the joint's mean "
            "speed as a share of its fastest phase and the row's spikes as a "
            "share of the CPG burst, each rounded to the nearest count the drive "
            "LIF can produce on that burst; the score is the share of phases "
            "where the two match (per-phase values in rate_phases). Not "
            "chance-anchored; drive-LIF rows only. Scored over the "
            "plotted window [t_lo, t_hi)."),
        "residual_note": ("residual = timing-neuron circular mean phase minus "
                          "the phase of the first Fourier component of that "
                          "leg's first gait-table column; a consistent "
                          "reference, not a biomechanical footfall event"),
    }
    blob["checkpoint"] = str(args.ckpt)
    blob["alignment_horizons"] = {"velocity": float(args.align_vel_tau),
                                  "corner": float(args.align_cor_tau)}
    p = out_path(out_dir, f"timing_summary{data_sfx}.json")
    p.write_text(json.dumps(blob, indent=2))
    print(f"    [saved] {p}")

    # The alignment numbers alone as a flat table (one row per gait and row): easy to open or stack
    # across runs and checkpoints.
    import csv as _csv
    pc = out_path(out_dir, f"alignment_scores{data_sfx}.csv")
    with open(pc, "w", newline="") as fh:
        wr = _csv.writer(fh)
        wr.writerow(["checkpoint", "gait", "row_kind", "row", "cols",
                     "align_velocity", "align_corner", "align_rate",
                     "rate_per_cycle", "dead"])
        for gname in plotted:
            for r in summary.get(gname, []):
                fmt = lambda v: "" if v is None else f"{v:.4f}"
                wr.writerow([args.ckpt, gname, r.get("row_kind", ""),
                             r["timing_neuron"],
                             " ".join(str(c) for c in r["cols"]),
                             fmt(r.get("alignment_velocity")),
                             fmt(r.get("alignment_corner")),
                             fmt(r.get("alignment_rate")),
                             f"{r['rate_per_cycle']:.3f}", int(r["dead"])])
    print(f"    [saved] {pc}")
    print(f"\nDone — {out_dir.resolve()}")
    return rmse


# ═══════════════════════════════════════════════════════════════════
# Driver
# ═══════════════════════════════════════════════════════════════════

def run_publication(model_dir, out_dir=None, args=None):
    """Everything the CLI does, callable from visualize.py."""

    args = args if args is not None else default_args()
    model_dir = Path(model_dir)
    out_dir = Path(out_dir) if out_dir is not None else model_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\nModel  : {model_dir}\n"
          f"Output : {(out_dir / 'publication').resolve()}\n")

    print("[1/3] Loading run ...")
    cfg, model, arch = load_run(model_dir, args.ckpt, args.cfg, device)
    model.eval()

    gait_files = cfg_get(cfg, "gait_files") or GAIT_FILES_BY_N.get(
        int(cfg_get(cfg, "n_cpg_neurons", 4)))
    gaits_dir = Path(PROJECT_DIR,
                     args.gaits_dir)
    tables_orig, all_names = load_gait_tables(gait_files, gaits_dir)
    n_joints = int(cfg_get(cfg, "n_joints", tables_orig[0].shape[1]))
    tgt_range = (float(cfg_get(cfg, "global_min", -124.0)),
                 float(cfg_get(cfg, "global_max", 124.0)))
    cfg_legs = cfg_get(cfg, "leg_cols")
    leg_cols = ([list(c) for c in cfg_legs] if cfg_legs else
                default_leg_layout(int(cfg_get(cfg, "n_cpg_neurons", 4)),
                                   n_joints)[1])
    print(f"  gaits: {all_names}")
    print(f"  legs : {leg_cols}")

    print("\n[2/3] Replaying the CPG ...")
    phase_zero = float(cfg_get(cfg, "phase_zero", 0.0))
    # Cropped so step 0 is a gait-table restart: the figures' windows start a whole number of
    # periods in, so they start with every gait at row 0 (see replay_from_restart).
    spikes, onsets, period, phase, _, restarts = replay_from_restart(cfg, args.n_steps,
                                                                     phase_zero)
    # Targets are looked up by phase exactly as training builds them (gt_degrees), so the
    # tables get training's resolution: target_rows, or before that option existed, the
    # longest table (same fallback as run_visualization).
    target_rows = int(cfg_get(cfg, "target_rows",
                              max(t.shape[0] for t in tables_orig)))
    tables, _ = upsample_gait_tables(tables_orig, all_names, target_rows,
                                     verbose=False)
    print(f"  period {period:.1f} steps, {spikes.shape[0]} steps replayed")

    print("\n[3/3] Figures ...")
    with publication_style(args.font_scale):
        fig_reconstruction(model, spikes, tables, device, tgt_range,
                           all_names, leg_cols, period, out_dir,
                           gaits=_split(args.pub_recon_gaits),
                           n_cycles=args.pub_cycles,
                           phase=phase, phase_zero=phase_zero)
        # Whole cycles from a cycle start, then the same sequence at random phases with the
        # diagnostic transitions.png's segment settings and seed.
        for seed in (None, args.transition_seed):
            fig_transitions(model, spikes, tables, device, tgt_range,
                            all_names, leg_cols, period, out_dir,
                            sequence=_split(args.pub_transition_seq),
                            cycles_per_gait=args.pub_cycles_per_gait,
                            phase=phase, phase_zero=phase_zero,
                            random_seed=seed,
                            min_cycles=args.transition_min_cycles,
                            max_cycles=args.transition_max_cycles)
        fig_training_curves(model_dir, out_dir)
        for nm in _split(args.pub_align_gaits) or [all_names[0]]:
            gi = resolve_gaits([nm], all_names, "--pub_align_gaits")[0]
            for dense in (False, True):
                fig_timing_alignment(
                    model, spikes, tables, device, tgt_range, all_names,
                    leg_cols, period, onsets, out_dir, gait=gi,
                    n_cycles=args.pub_cycles, dense=dense)
    print("\n  NPJ figures ...")
    _npj_figure_3(model, spikes, phase, restarts, period, tables, all_names, leg_cols,
                  device, tgt_range, phase_zero, out_dir, args)
    _npj_figure_4(model, cfg, spikes, phase, restarts, period, tables, all_names, leg_cols,
                  device, tgt_range, phase_zero, out_dir, args)
    print("\nDone.")


def _npj_window(restarts, period, n_cycles, n_total):
    """[t0, t1) for an NPJ panel: t0 the first gait-table restart after NPJ_WARM_CYCLES of
    free-running, t1 exactly n_cycles restarts later when n_cycles is whole (so the axis
    ends on a cycle boundary even when real-CPG cycles differ by a step), else
    t0 + round(n_cycles * period)."""
    r = np.asarray(restarts)
    t0 = restart_at_or_after(r, int(round(NPJ_WARM_CYCLES * period)))
    i0 = int(np.searchsorted(r, t0))
    if float(n_cycles).is_integer() and i0 + int(n_cycles) < len(r):
        t1 = int(r[i0 + int(n_cycles)])
    else:
        t1 = t0 + int(round(n_cycles * period))
    if t1 > n_total:
        raise SystemExit(f"NPJ figures need {t1} replayed steps; raise --n_steps.")
    return t0, t1


def _npj_drive(model, spikes, gi, device, t0, t1):
    """The timing layer's spikes (t1 - t0, G, C) over [t0, t1), free-run from step 0 as the
    full model runs, so the state at t0 is the state the predictions below start from."""
    xs = torch.as_tensor(spikes[:t1], dtype=torch.float32, device=device).unsqueeze(1)
    gs = torch.full((t1, 1), int(gi), dtype=torch.long, device=device)
    with torch.no_grad():
        tr = model.drive_spikes_only(xs, gs)                 # (t1, 1, G, C)
    return tr[:, 0].cpu().numpy()[t0:t1]


def _npj_figure_3(model, spikes, phase, restarts, period, tables, all_names, leg_cols,
                  device, tgt_range, phase_zero, out_dir, args):
    """NPJ Figure 3a (one per --pub_align_gaits gait) and 3b (--pub_group_gaits)."""
    if not getattr(model, "drive_lif", False):
        print("    (skipping NPJ Figure 3: needs a timing layer of drive LIFs, i.e. "
              "--arch neuromod_grouped, or timing_grouped under --drive_source cpg_lif)")
        return
    group_cols = [list(c) for c in model.group_cols]
    with npj_style():
        t0, t1 = _npj_window(restarts, period, NPJ_FIG3A_CYCLES, len(spikes))
        x = cycle_axis(phase[t0:t1], phase_zero)
        for nm in _split(args.pub_align_gaits) or [all_names[0]]:
            gi = resolve_gaits([nm], all_names, "--pub_align_gaits")[0]
            pred, _ = predict_and_membranes(model, spikes[:t1], gi, device, t0, tgt_range,
                                            keep_membranes=False)
            fig_npj_timing_alignment(
                spikes[t0:t1], x, np.asarray(pred), _npj_drive(model, spikes, gi, device,
                                                               t0, t1),
                tables[gi], leg_cols, group_cols, out_dir,
                f"npj_fig3a_timing_alignment_{all_names[gi]}",
                legs=npj_fig3a_legs(all_names[gi]))
        names = _split(args.pub_group_gaits) or []
        if names:
            t0, t1 = _npj_window(restarts, period, NPJ_FIG3B_CYCLES, len(spikes))
            x = cycle_axis(phase[t0:t1], phase_zero)
            gis = resolve_gaits(names, all_names, "--pub_group_gaits")
            panels = [(npj_gait_label(all_names[gi]), x,
                       _npj_drive(model, spikes, gi, device, t0, t1)) for gi in gis]
            fig_npj_timing_grouping(panels, spikes.shape[1], leg_cols, group_cols, out_dir,
                                    "npj_fig3b_timing_grouping_" +
                                    "_".join(all_names[gi] for gi in gis))


def _npj_free_run(model, spikes, gaits, device, tgt_range):
    """Free-run from zero state over spikes (L, C), output in degrees (L, J). gaits: (L,)
    int gait indices, or (L, max_gaits) float gait vectors (neuromod only)."""
    lo, hi = tgt_range
    x = torch.as_tensor(spikes, dtype=torch.float32, device=device).unsqueeze(1)
    g = np.asarray(gaits)
    gg = (torch.as_tensor(g.astype(np.int64), device=device).unsqueeze(1) if g.ndim == 1
          else torch.as_tensor(g.astype(np.float32), device=device).unsqueeze(1))
    with torch.no_grad():
        y = model(x, gg)[0]
    return y[:, 0].cpu().numpy() * (hi - lo) / 2.0 + (hi + lo) / 2.0


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _npj_figure_4(model, cfg, spikes, phase, restarts, period, tables, all_names, leg_cols,
                  device, tgt_range, phase_zero, out_dir, args):
    """NPJ Figure 4: 4a reconstruction (--pub_recon_gaits) + RMSE bars, 4b transitions
    (--pub_transition_seq) + settling times, 4c gait mix (--pub_mix_gaits, --pub_mix_alpha)
    + RMSE vs alpha. Every RMSE is over all joints and the NPJ_RMSE_CYCLES window that
    starts with 4a's plotted window."""
    cols = list(leg_cols[NPJ_FIG4_LEG])
    jn = joint_type_names(len(cols))
    G = len(all_names)
    with npj_style():
        # ── steady free runs of every gait: 4a, the RMSE bars, the settling bands ──
        t0, t1 = _npj_window(restarts, period, NPJ_RMSE_CYCLES, len(spikes))
        ph = phase[t0:t1]
        x = cycle_axis(ph, phase_zero)
        n_show = int(np.searchsorted(x, NPJ_FIG4_CYCLES - 1e-9))
        gts = {g: gt_degrees(tables, ph, g, phase_zero) for g in range(G)}
        preds = {g: _npj_free_run(model, spikes[:t1], np.full(t1, g), device,
                                  tgt_range)[t0:] for g in range(G)}
        rmse = {g: _rmse(preds[g], gts[g]) for g in range(G)}
        stored = cfg_get(cfg, "per_joint_rmse_deg")
        print(f"    RMSE over all joints, {NPJ_RMSE_CYCLES:g} cycles from step {t0} (deg)"
              + ("; 'stored' = the config's per_joint_rmse_deg pooled the same way, from "
                 "the end-of-training visualization (a different window)" if stored else ""))
        for g in range(G):
            st = ""
            if stored is not None and g < len(stored):
                st = f"   stored {float(np.sqrt(np.mean(np.square(stored[g])))):6.2f}"
            print(f"      {all_names[g]:<18} {rmse[g]:6.2f}{st}")
        print(f"      {'mean +- sd':<18} {np.mean(list(rmse.values())):6.2f} +- "
              f"{np.std(list(rmse.values())):.2f}")

        shown = resolve_gaits(_split(args.pub_recon_gaits) or [], all_names,
                              "--pub_recon_gaits")
        fig_npj_reconstruction(
            [(npj_gait_label(all_names[g]), x[:n_show], preds[g][:n_show][:, cols],
              gts[g][:n_show][:, cols]) for g in shown], jn, out_dir,
            "npj_fig4a_reconstruction_" + "_".join(all_names[g] for g in shown))
        fig_npj_rmse_bars([(npj_gait_label(all_names[g]), rmse[g], g in shown) for g in range(G)],
                          out_dir, "npj_fig4a_rmse")

        # ── 4b: one free run through the sequence, random segment lengths ──
        seq = resolve_gaits(_split(args.pub_transition_seq) or [], all_names,
                            "--pub_transition_seq")
        if len(seq) < 2:
            raise SystemExit("--pub_transition_seq needs at least two gaits")
        lens = transition_schedule(len(seq), period, *NPJ_FIG4B_SEG_CYCLES,
                                   args.transition_seed)
        tb = restart_at_or_after(restarts, int(round(NPJ_WARM_CYCLES * period)))
        tot = int(lens.sum())
        if tb + tot > len(spikes):
            raise SystemExit(f"NPJ Figure 4b needs {tb + tot} replayed steps; raise --n_steps.")
        g_step = np.r_[np.full(tb, seq[0]), np.repeat(seq, lens)]
        pred_b = _npj_free_run(model, spikes[:tb + tot], g_step, device, tgt_range)[tb:]
        phb = phase[tb:tb + tot]
        xb = cycle_axis(phb, phase_zero)
        tgt_b = np.empty_like(pred_b)
        for g in set(seq):
            m = g_step[tb:] == g
            tgt_b[m] = gt_degrees(tables, phb, g, phase_zero)[m]
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        win = max(int(round(period / (2 * spikes.shape[1]))), 1)
        levels = {g: steady_level(np.sqrt(np.mean((preds[g] - gts[g]) ** 2, axis=1)), win)
                  for g in range(G)}
        st_b, size_b = _npj_settle_switches(
            pred_b, {g: gt_degrees(tables, phb, g, phase_zero) for g in set(seq)}, seq,
            lens, period, spikes.shape[1], levels)
        for k in range(1, len(seq)):
            s_k = "never" if st_b[k - 1] is None else f"{st_b[k - 1]} steps"
            print(f"    4b switch {k}: {all_names[seq[k - 1]]} -> {all_names[seq[k]]} at "
                  f"cycle {xb[starts[k]]:.2f} (table phase {xb[starts[k]] % 1:.2f}): "
                  f"switch size {size_b[k - 1]:.1f} deg, settled {s_k}")
        fig_npj_transitions(xb, pred_b[:, cols], tgt_b[:, cols], [float(xb[a]) for a in starts],
                            [npj_gait_label(all_names[g]) for g in seq], jn, out_dir,
                            "npj_fig4b_transitions")

        # ── 4b side plot: settling time over many random switches ──
        _npj_settling(model, cfg, period, tables, all_names, levels, device, tgt_range,
                      phase_zero, out_dir, args, spikes.shape[1])

        # ── 4c: gait vector blends ──
        if not hasattr(model, "gait_vector"):
            print("    (skipping NPJ Figure 4c: this model takes no float gait vector; "
                  "needs --arch neuromod_grouped)")
            return
        mix = resolve_gaits(_split(args.pub_mix_gaits) or [], all_names, "--pub_mix_gaits")
        if len(mix) != 2 or mix[0] == mix[1]:
            raise SystemExit("--pub_mix_gaits needs two different gaits, e.g. tripod,tripod_left")
        a_mid = float(args.pub_mix_alpha)
        if not 0.0 < a_mid < 1.0:
            raise SystemExit("--pub_mix_alpha must be strictly between 0 and 1")
        gA, gB = mix
        M = int(model.max_gaits)
        alphas = sorted({*NPJ_MIX_ALPHAS, a_mid})
        res = {}
        for a in alphas:
            Wv = np.zeros((t1, M), np.float32)
            Wv[:, gA] = 1.0 - a
            Wv[:, gB] = a
            p = _npj_free_run(model, spikes[:t1], Wv, device, tgt_range)[t0:]
            tg = (1.0 - a) * gts[gA] + a * gts[gB]
            res[a] = (p, tg, _rmse(p, tg), min(_rmse(tg, gts[gA]), _rmse(tg, gts[gB])))
        # A one-hot float vector must reproduce the index run exactly.
        print(f"    4c check, float one-hot vs index run: alpha 0 {res[0.0][2]:.4f} vs "
              f"{rmse[gA]:.4f}, alpha 1 {res[1.0][2]:.4f} vs {rmse[gB]:.4f} deg")
        print(f"    4c RMSE over all joints vs the blended target (deg); 'from nearest' = the "
              f"blend vs the nearer trained gait")
        for a in alphas:
            print(f"      alpha {a:4.2f}: SNN {res[a][2]:6.2f}   blend from nearest "
                  f"{res[a][3]:6.2f}")
        la, lb = npj_gait_label(all_names[gA]), npj_gait_label(all_names[gB])
        show = [(0.0, f"\u03b1 = 0 ({la})"), (a_mid, f"\u03b1 = {a_mid:g}"),
                (1.0, f"\u03b1 = 1 ({lb})")]
        fig_npj_gait_mix([(a, t, x[:n_show], res[a][0][:n_show][:, cols],
                           res[a][1][:n_show][:, cols]) for a, t in show],
                         (la, lb), [a_mid], jn, out_dir,
                         f"npj_fig4c_gait_mix_{all_names[gA]}_{all_names[gB]}")
        fig_npj_mix_rmse(alphas, [res[a][2] for a in alphas], out_dir,
                         f"npj_fig4c_mix_rmse_{all_names[gA]}_{all_names[gB]}")


def _npj_settle_switches(pred, gt_of, seq, lens, period, n_cpg, levels):
    """Settling times (steps; None = censored) of the switches in one free run.

    pred (n, J) deg over the run; gt_of[g] (n, J) gait g's target over the same steps; seq,
    lens the gaits and their segment lengths. Error = per-step RMS over all joints vs the
    active gait. Tolerance band of switch k = the new gait's steady level (levels[g], P95
    of the smoothed steady error) + NPJ_SETTLE_TOL x the switch size, the RMS change of
    the target itself over the first cycle (old gait's target vs new's, same steps).
    Smoothing: half an inter-burst gap. Hold: NPJ_SETTLE_HOLD_CYCLES.
    Returns (settle, size): per switch, settling steps and switch size (deg).
    """
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    ends = np.cumsum(lens)
    g_step = np.repeat(seq, lens)
    tgt = np.empty_like(pred)
    for g in set(seq):
        m = g_step == g
        tgt[m] = gt_of[g][m]
    err = np.sqrt(np.mean((pred - tgt) ** 2, axis=1))
    one = int(round(period))
    size, tol = [], []
    for k in range(1, len(seq)):
        a = int(starts[k]); b = min(a + one, int(ends[k]))
        d = float(np.sqrt(np.mean((gt_of[seq[k - 1]][a:b] - gt_of[seq[k]][a:b]) ** 2)))
        size.append(d)
        tol.append(levels[seq[k]] + NPJ_SETTLE_TOL * d)
    win = max(int(round(period / (2 * n_cpg))), 1)
    st = settling_times(err, starts[1:], ends[1:], tol, win,
                        int(round(NPJ_SETTLE_HOLD_CYCLES * period)))
    return st, size


def _npj_settling(model, cfg, period, tables, all_names, levels, device, tgt_range,
                  phase_zero, out_dir, args, n_cpg):
    """Settling time after NPJ_SETTLE_SWITCHES random switches (random gaits, never the
    same twice in a row; segments of --transition_min/max_cycles), on a fresh replay long
    enough for them, by _npj_settle_switches. Compared with the wait until the next cycle
    start that a controller switching only there would have for the same command."""
    G = len(all_names)
    rng = np.random.default_rng(args.transition_seed)
    seq = [int(rng.integers(G))]
    while len(seq) < NPJ_SETTLE_SWITCHES + 1:
        g = int(rng.integers(G))
        if g != seq[-1]:
            seq.append(g)
    lens = transition_schedule(len(seq), period, args.transition_min_cycles,
                               args.transition_max_cycles, args.transition_seed + 1)
    warm = int(round(NPJ_WARM_CYCLES * period))
    need = warm + int(lens.sum()) + int(3 * period)
    print(f"    settling: replaying {need} steps for {NPJ_SETTLE_SWITCHES} switches ...")
    spk, _, _, ph, _, rs = replay_from_restart(cfg, need, phase_zero)
    t0 = restart_at_or_after(rs, warm)
    tot = int(lens.sum())
    phw = ph[t0:t0 + tot]
    if np.isnan(phw).any():
        raise SystemExit("settling: CPG phase undefined in the window; the replay is too short.")
    g_step = np.r_[np.full(t0, seq[0]), np.repeat(seq, lens)]
    pred = _npj_free_run(model, spk[:t0 + tot], g_step, device, tgt_range)[t0:]
    gt_of = {g: gt_degrees(tables, phw, g, phase_zero) for g in set(seq)}
    st, size = _npj_settle_switches(pred, gt_of, seq, lens, period, n_cpg, levels)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    wait = [restart_at_or_after(rs, t0 + int(a)) - (t0 + int(a)) for a in starts[1:]]
    ok = [s for s in st if s is not None]
    n_cens = len(st) - len(ok)
    q = np.percentile(ok, [25, 50, 75]) if ok else [np.nan] * 3
    qw = np.percentile(wait, [25, 50, 75])
    print(f"    settling (steps; band = steady P95 + {NPJ_SETTLE_TOL:g} x switch size, held "
          f"{NPJ_SETTLE_HOLD_CYCLES:g} cycle): median {q[1]:.0f} (IQR {q[0]:.0f}-{q[2]:.0f}) "
          f"over {len(ok)} switches, mean {np.mean(ok) if ok else np.nan:.0f}; wait for a "
          f"cycle start: median {qw[1]:.0f} (IQR {qw[0]:.0f}-{qw[2]:.0f}); period {period:.0f}")
    if n_cens:
        print(f"    WARNING: {n_cens} of {len(st)} switches never settled within their "
              f"segment; they are left out of the plot, which therefore understates "
              f"settling time.")
    fig_npj_settling(ok, wait, out_dir, "npj_fig4b_settling")


def _split(v):
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


build_parser = _build_parser          # public name for visualize.py