"""
Compare an inference log against a linear mix of gait tables
=============================================================
Builds the target a mixed gait vector "should" give if the model interpolated in joint
space, e.g. 0.5 * tripod + 0.5 * tripod_left, and compares the logged joint outputs
against it and against each pure gait.

The mix is taken between the tables in degrees, then looked up at each logged step's
phase exactly as training builds targets (same upsampling to the config's target_rows,
same phase from neuron-0 burst onsets, same phase_zero, same row lookup). Because the
lookup is linear in the table, the mixed target equals the mix of the pure targets.

The log does not record the gait vector (inference.py logs gait_state.index), so pass
the gaits and weights that were actually fed in.

Usage
-----
    python compare_gait_mix.py --model_dir run7 --gaits tripod tripod_left --weights 0.5 0.5
    python compare_gait_mix.py --model_dir run7 --log inference_log_20261214_101500.npz \
        --gaits tripod tripod_left --weights 0.5 0.5 --plot_cycles 3
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

# submodules.cpg calls matplotlib.use("Agg") on import, which would make plt.show() a
# silent no-op. Resolve this machine's default (GUI) backend first and restore it after.
_DEFAULT_BACKEND = matplotlib.get_backend()

from submodules.common import cfg_get, find_run_dir, in_path, joint_type_names, outputs_path
from submodules.cpg import cpg_phase, restart_at_or_before, table_restarts
from submodules.data import build_targets, load_gait_tables, upsample_gait_tables

import matplotlib.pyplot as plt  # noqa: E402  (after the submodules, see above)
plt.switch_backend(_DEFAULT_BACKEND)

this_file_dir = os.path.dirname(os.path.abspath(__file__))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model_dir", type=str, default="",
                    help="Resolved as outputs/<model_dir>, or as "
                         "outputs/<phase>/<model_dir> if only that exists; same as "
                         "inference.py.")
    ap.add_argument("--cfg", type=str, default="cpg_lif_snn_config.json")
    ap.add_argument("--log", type=str, default=None,
                    help="Log file name in outputs/<model_dir>/inference_logs/. "
                         "Default: the newest inference_log_*.npz there.")
    ap.add_argument("--gaits", type=str, nargs="+", required=True,
                    help="Gait table names to mix, e.g. tripod tripod_left.")
    ap.add_argument("--weights", type=float, nargs="+", required=True,
                    help="One weight per --gaits entry, as fed in the gait vector.")
    ap.add_argument("--gaits_dir", type=str, default="../gaits",
                    help="Resolved as this_file_dir/<gaits_dir>, same as train.py.")
    ap.add_argument("--plot_cycles", type=float, default=4.0,
                    help="Cycles shown in the plot (the last ones in the log).")
    ap.add_argument("--leg", type=int, default=0,
                    help="Leg shown in the pop-up window (one axis per joint type).")
    ap.add_argument("--max_lag_frac", type=float, default=0.1,
                    help="Search +- this fraction of a period for the lag that "
                         "minimizes RMSE vs the mix, per joint.")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="Resolved as outputs/<out_dir>. Default: "
                         "<model_dir>/inference_logs, next to the log.")
    return ap


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def best_lag(pred, targ, max_lag):
    """Lag (steps) in [-max_lag, max_lag] minimizing RMSE of pred[t] vs targ[t - lag],
    on the overlapping steps. Positive lag = the output trails the target."""
    best = (0, rmse(pred, targ))
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            continue
        p, t = (pred[lag:], targ[:-lag]) if lag > 0 else (pred[:lag], targ[-lag:])
        e = rmse(p, t)
        if e < best[1]:
            best = (lag, e)
    return best


def main():
    args = build_parser().parse_args()
    if len(args.gaits) != len(args.weights):
        raise SystemExit(f"--gaits has {len(args.gaits)} entries but --weights has "
                         f"{len(args.weights)}.")
    w = np.asarray(args.weights, dtype=np.float64)
    if abs(w.sum() - 1.0) > 1e-6:
        print(f"  NOTE: weights sum to {w.sum():g}, not 1. The mix is taken as given "
              f"(not renormalized), matching what the gait vector fed the model.")

    model_dir = find_run_dir(this_file_dir, args.model_dir)
    cfg_path = in_path(model_dir, args.cfg)
    cfg = json.loads(Path(cfg_path).read_text())

    log_dir = Path(model_dir, "inference_logs")
    if args.log is None:
        logs = sorted(log_dir.glob("inference_log_*.npz"))
        if not logs:
            raise SystemExit(f"No inference_log_*.npz in {log_dir}.")
        log_path = logs[-1]
    else:
        log_path = Path(log_dir, args.log)
    out_dir = (log_dir if args.out_dir is None
               else outputs_path(this_file_dir, args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(log_path)
    spikes, joints = d["cpg"], d["joints"].astype(np.float64)
    print(f"Log    : {log_path}  ({len(joints)} steps, {joints.shape[1]} joints)")

    # ── Targets, built the way training builds them ──────────────────
    tables_orig, names = load_gait_tables(args.gaits, Path(this_file_dir, args.gaits_dir))
    target_rows = cfg_get(cfg, "target_rows")
    if target_rows is None:
        print("  NOTE: config has no target_rows; upsampling to the largest of these "
              "tables, which matches training only if one of them was the largest.")
    tables, _ = upsample_gait_tables(tables_orig, names, target_rows=target_rows,
                                     verbose=False)
    tables = [t.astype(np.float64) for t in tables]
    if tables[0].shape[1] != joints.shape[1]:
        raise SystemExit(f"Tables have {tables[0].shape[1]} columns, log has "
                         f"{joints.shape[1]} joints.")
    mix = sum(wi * t for wi, t in zip(w, tables))

    onsets, period, phase, _ = cpg_phase(spikes)
    # The log's first neuron-0 spike is counted as an onset, but it usually falls mid-burst, so the
    # first phase ramp is too short: phase starts at the second onset (as in replay_from_restart).
    phase[:onsets[1]] = np.nan
    phase_zero = float(cfg_get(cfg, "phase_zero", 0.0))
    trained_period = cfg_get(cfg, "cpg_period_steps")
    print(f"Period : {period:.1f} steps in the log"
          + (f" (config: {float(trained_period):.1f})" if trained_period else ""))

    # build_targets normalizes by the min/max of the tables it is given; undo it.
    tg, valid, (lo, hi) = build_targets(phase, [mix] + tables, phase_zero=phase_zero)
    tg = (tg.astype(np.float64) + 1.0) / 2.0 * (hi - lo + 1e-8) + lo
    t_mix, t_pure = tg[0], tg[1:]
    idx = np.where(valid)[0]
    print(f"Valid  : {len(idx)} of {len(joints)} steps (between the second and last "
          f"neuron-0 burst onset)")

    # ── Numbers ──────────────────────────────────────────────────────
    J = joints[idx]
    legs = cfg_get(cfg, "leg_cols") or [list(range(J.shape[1]))]
    jnames = joint_type_names(max(len(leg) for leg in legs))
    max_lag = max(int(round(args.max_lag_frac * period)), 1)
    mix_label = " + ".join(f"{wi:g}*{n}" for wi, n in zip(w, names))

    print(f"\nRMSE (deg) of the logged output vs each target, per joint. "
          f"lag = best shift within +-{max_lag} steps vs the mix.")
    head = (f"  {'leg':>4} {'joint':<8} {'vs mix':>8} "
            + "".join(f"{'vs ' + n:>16}" for n in names)
            + f" {'lag':>5} {'at lag':>8}")
    print(head)
    per_joint = {}
    for l, leg in enumerate(legs):
        for k, col in enumerate(leg):
            e_mix = rmse(J[:, col], t_mix[idx, col])
            e_pure = [rmse(J[:, col], tp[idx, col]) for tp in t_pure]
            lag, e_lag = best_lag(J[:, col], t_mix[idx, col], max_lag)
            per_joint[col] = (e_mix, e_pure, lag, e_lag)
            print(f"  {l:>4} {jnames[k]:<8} {e_mix:8.2f} "
                  + "".join(f"{e:16.2f}" for e in e_pure)
                  + f" {lag:5d} {e_lag:8.2f}")
    all_mix = rmse(J, t_mix[idx])
    all_pure = [rmse(J, tp[idx]) for tp in t_pure]
    print(f"\n  overall: vs mix {all_mix:.2f} deg   "
          + "   ".join(f"vs {n} {e:.2f}" for n, e in zip(names, all_pure)))
    gap = [rmse(t_mix[idx], tp[idx]) for tp in t_pure]
    print("  for scale, the mix itself differs from each pure gait by: "
          + "   ".join(f"{n} {e:.2f}" for n, e in zip(names, gap)) + " deg")

    # ── Plot: last plot_cycles cycles, one panel per leg x joint ─────
    n = min(len(idx), max(int(round(args.plot_cycles * period)), 1))
    # Start on a gait-table restart: the last one that leaves n valid steps after it.
    end = int(idx[-1]) + 1
    rs = table_restarts(phase, phase_zero)
    start = (restart_at_or_before(rs, end - n) if len(rs) and rs[0] <= end - n
             else int(rs[0]) if len(rs) else int(idx[0]))
    sel = np.arange(start, min(start + n, end))
    ncol = max(len(leg) for leg in legs)
    fig = Figure(figsize=(5 * ncol, 2.5 * len(legs)))
    axes = fig.subplots(len(legs), ncol, sharex=True, squeeze=False)
    pure_colors = ["#457b9d", "#2a9d8f", "#e9c46a", "#8d99ae"]
    for l, leg in enumerate(legs):
        for k in range(ncol):
            ax = axes[l][k]
            if k >= len(leg):
                ax.set_visible(False)
                continue
            col = leg[k]
            for i, (tp, nm) in enumerate(zip(t_pure, names)):
                ax.plot(sel, tp[sel, col], color=pure_colors[i % len(pure_colors)],
                        lw=0.9, ls="--", alpha=0.8, label=nm)
            ax.plot(sel, t_mix[sel, col], color="k", lw=1.4, label="mix target")
            ax.plot(sel, joints[sel, col], color="#e63946", lw=1.4, label="inference")
            e_mix, e_pure, lag, _ = per_joint[col]
            ax.set_title(f"leg{l} {jnames[k]} (col{col})  RMSE vs mix {e_mix:.1f}\u00b0"
                         f"  lag {lag:+d}", fontsize=9)
            ax.grid(alpha=0.25)
        axes[l][0].set_ylabel(f"leg{l} (deg)", fontsize=8)
    for k in range(ncol):
        axes[-1][k].set_xlabel("logged step")
    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle(f"{log_path.stem}: inference vs {mix_label}   (overall RMSE vs mix "
                 f"{all_mix:.2f}\u00b0)", fontsize=11)
    fig.tight_layout()
    stem = "mix_" + "_".join(f"{n}{wi:g}" for n, wi in zip(names, w))
    png = Path(out_dir, f"{log_path.stem}_{stem}.png")
    fig.savefig(png, dpi=110)
    print(f"\nplot -> {png}")

    # ── Pop-up: one leg, one axis per joint type, mix target vs inference ──
    if not 0 <= args.leg < len(legs):
        raise SystemExit(f"--leg {args.leg} out of range: this model has "
                         f"{len(legs)} legs (0..{len(legs) - 1}).")
    leg = legs[args.leg]
    # Left column: mix target vs inference. Right column: the pure gait targets.
    pfig, paxes = plt.subplots(len(leg), 2, sharex=True, sharey="row", squeeze=False,
                               figsize=(18, 2.6 * len(leg)))
    for k, col in enumerate(leg):
        ax = paxes[k][0]
        ax.plot(sel, t_mix[sel, col], color="k", lw=1.4, label=f"mix: {mix_label}")
        ax.plot(sel, joints[sel, col], color="#e63946", lw=1.4, label="inference")
        e_mix, _, lag, _ = per_joint[col]
        ax.set_title(f"leg{args.leg} {jnames[k]} (col{col})   RMSE vs mix "
                     f"{e_mix:.1f}\u00b0   lag {lag:+d}", fontsize=10)
        ax.set_ylabel("deg")
        ax.grid(alpha=0.25)
        ax = paxes[k][1]
        for i, (tp, nm) in enumerate(zip(t_pure, names)):
            ax.plot(sel, tp[sel, col], color=pure_colors[i % len(pure_colors)],
                    lw=1.4, label=f"{nm} (pure)")
        ax.set_title(f"leg{args.leg} {jnames[k]} (col{col})   pure gaits   "
                     + "   ".join(f"{nm} {d:.1f}\u00b0 from mix"
                                  for nm, d in zip(names, [rmse(tp[idx, col], t_mix[idx, col])
                                                           for tp in t_pure])),
                     fontsize=10)
        ax.grid(alpha=0.25)
    for c in range(2):
        paxes[0][c].legend(fontsize=8, loc="best")
        paxes[-1][c].set_xlabel("logged step")
    pfig.suptitle(f"{log_path.stem}: leg{args.leg}", fontsize=11)
    pfig.tight_layout()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo",
                                                "pgf", "template"):
        plt.show()
    else:
        print(f"  NOTE: backend {matplotlib.get_backend()!r} cannot open a window "
              f"(no display?), so the pop-up was skipped.")


if __name__ == "__main__":
    main()