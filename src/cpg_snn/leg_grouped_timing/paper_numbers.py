"""
Numbers for the paper
=====================
Measures one or more trained runs and writes, per run, paper_numbers.json (everything) and
paper_numbers.md (readable, with the LaTeX for Table tab:accuracy). With two or more runs it
also prints a side-by-side comparison and writes outputs/paper_numbers_compare.md.

What it measures (definitions match the paper's Methods):
  steady      free-running RMSE / MAE per gait and joint: validation region, 2-cycle zero-state
              warm-up, then --cycles cycles (same window as visualize.py's reconstruction)
  post-switch every (source a, target b != a, phase offset) from a zero state: a for 2 cycles
              plus the offset, then b; RMSE over the next --settle steps, pooled per joint
  transitions the same runs, scored over --settle_cycles after the switch: settling time (first
              step after which the error stays below --settle_deg to the end of the window),
              with the error taken as the max and as the mean over joints; peak deviation (max
              |error| over joints and steps); and the wait of a controller that can switch only
              at phase 0
  mixing      w*e_a + (1-w)*e_b for forward+left and backward+right ("within" footfall order)
              and forward+right, backward+left ("cross"), against the row-wise table blend
  alignment   rate-based alignment score (analysis.alignment_rate) per sub-network and gait,
              over visualize.py's window (4 warm-up cycles, --align_cycles scored)
  timing      per sub-network and gait, the fraction of each CPG channel's burst passed by the
              timing layer; distance between gaits = mean |difference|, within vs between
              footfall orders
  size        parameters (allocated, and used: without the unused FiLM shift, synaptic decays
              and empty gait slots), neurons
  training    epochs, best val, GPU, wall-clock

Usage
-----
    python paper_numbers.py --model_dir runH64
    python paper_numbers.py --model_dir runH48 runH64            # both, plus the comparison
    python paper_numbers.py --model_dir runH64 --ckpt epoch100.pt
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from submodules.analysis import alignment_rate, rate_context
from submodules.common import PROJECT_DIR, cfg_get, find_run_dir, joint_type_names, outputs_path
from submodules.cpg import cpg_phase, replay_cpg
from submodules.data import (GAIT_FILES_BY_N, build_targets, load_gait_tables,
                             upsample_gait_tables)
from submodules.run_io import load_run

this_file_dir = os.path.dirname(os.path.abspath(__file__))
DIRS = ("forwards", "backwards", "left", "right")
ORDER_A, ORDER_B = {"forwards", "left"}, {"backwards", "right"}   # shared footfall orders


def split_name(name):
    """'ripple_backwards' -> ('ripple', 'backwards'); 'tripod' -> ('tripod', 'forwards')."""
    parts = name.split("_")
    return ("_".join(parts[:-1]), parts[-1]) if parts[-1] in DIRS else (name, "forwards")


def label(name):
    base, d = split_name(name)
    d = {"forwards": "forward", "backwards": "backward"}.get(d, d)
    return f"{base[:1].upper()}{base[1:]} {d}"


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std()),
            "median": float(np.median(a)), "q25": float(np.percentile(a, 25)),
            "q75": float(np.percentile(a, 75)), "min": float(a.min()), "max": float(a.max())}


def find_key(d, key):
    """First value of `key` anywhere in a nested dict, else None."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


@torch.no_grad()
def measure(model_dir, args, device):
    cfg, model, arch = load_run(model_dir, args.ckpt, args.cfg, device)
    model.eval()
    gait_files = cfg_get(cfg, "gait_files") or GAIT_FILES_BY_N[int(cfg_get(cfg, "n_cpg_neurons"))]
    tables_orig, names = load_gait_tables(gait_files, Path(PROJECT_DIR, args.gaits_dir))
    rows = int(cfg_get(cfg, "target_rows", max(t.shape[0] for t in tables_orig)))
    tables, _ = upsample_gait_tables(tables_orig, names, rows, verbose=False)
    M, Mx = len(names), int(model.max_gaits)

    # CPG replay, phase, targets and the evaluation start, as in viz_pipeline.run_visualization.
    period_hint = float(cfg_get(cfg, "cpg_period_steps", 254.0))
    spikes = replay_cpg(cfg, int(40.0 * period_hint) + 400)
    onsets, P, phase, _ = cpg_phase(spikes)
    targets, valid, _ = build_targets(phase, tables, float(cfg_get(cfg, "phase_zero", 0.0)))
    phase_zero = float(cfg_get(cfg, "phase_zero", 0.0))
    lo, hi = float(cfg_get(cfg, "global_min", -124.0)), float(cfg_get(cfg, "global_max", 124.0))
    scale, shift = (hi - lo) / 2.0, (hi + lo) / 2.0
    deg = lambda a: a * scale + shift
    T_all, J = spikes.shape[0], targets.shape[2]
    warm, n_steps = int(round(2 * P)), int(round(args.cycles * P))
    t_split = int(T_all * (1.0 - float(cfg_get(cfg, "val_frac", 0.15))))
    t0 = max(t_split + 800, int(onsets[0]) + 800)
    if t0 + int(2.5 * args.cycles * P) > T_all:
        t0 = max(int(onsets[0]) + 800, T_all - int(2.5 * args.cycles * P))

    def run(lo_t, L, gait):
        """Network output in degrees, (L, B, J), on spikes[lo_t:lo_t+L]; gait (L, B) long or
        (L, B, Mx) float."""
        x = torch.tensor(spikes[lo_t:lo_t + L]).unsqueeze(1).expand(-1, gait.shape[1], -1)
        return deg(model(x.contiguous().to(device), gait.to(device))[0].cpu().numpy())

    # joint types from the leg layout
    leg_cols = [list(c) for c in (cfg_get(cfg, "leg_cols") or model.group_cols)]
    per_leg = len(leg_cols[0])
    types = joint_type_names(per_leg)
    kind = np.zeros(J, dtype=int)
    for grp in leg_cols:
        for k, c in enumerate(grp):
            kind[c] = k
    rng = np.array([max(t[:, j].max() for t in tables) - min(t[:, j].min() for t in tables)
                    for j in range(J)])
    v = valid[t0:t0 + n_steps]
    true_w = deg(np.transpose(targets[:, t0:t0 + n_steps], (1, 0, 2)))     # (n, M, J)

    # ── steady state ──
    out = run(t0 - warm, warm + n_steps,
              torch.arange(M).expand(warm + n_steps, M).contiguous())[warm:]
    err = out[v] - true_w[v]
    rmse, mae = np.sqrt((err ** 2).mean(0)), np.abs(err).mean(0)              # (M, J)

    # ── switches: post-switch RMSE and transitions from one batch ──
    K = args.switch_phases
    offs = [int(round(k * P / K)) for k in range(K)]
    W = max(args.settle, int(round(args.settle_cycles * P)))
    combos = [(a, b, o) for b in range(M) for a in range(M) if a != b for o in offs]
    L = warm + max(offs) + W
    gs = torch.empty(L, len(combos), dtype=torch.long)
    for i, (a, b, o) in enumerate(combos):
        gs[:warm + o, i], gs[warm + o:, i] = a, b
    out = run(t0 - warm, L, gs)
    sse, cnt = np.zeros((M, J)), np.zeros(M)
    settle = {"max": [], "mean": []}
    peak, wait = [], []
    for i, (a, b, o) in enumerate(combos):
        s0 = warm + o
        tt = np.arange(t0 + o, t0 + o + W)                 # absolute steps after the switch
        m = valid[tt]
        e = np.where(m[:, None], out[s0:s0 + W, i] - deg(targets[b, tt]), np.nan)
        sse[b] += np.nansum(e[:args.settle] ** 2, axis=0)
        cnt[b] += m[:args.settle].sum()
        a_e = np.abs(e)
        for agg, f in (("max", np.nanmax), ("mean", np.nanmean)):
            et = f(a_e, axis=1)
            bad = np.flatnonzero(~(et < args.settle_deg) & np.isfinite(et))
            settle[agg].append(np.nan if (bad.size and bad[-1] == W - 1)
                               else (0 if bad.size == 0 else int(bad[-1]) + 1))
        peak.append(float(np.nanmax(a_e)))
        ph = phase[t0 + o]
        wait.append(float((-ph) % 1.0) if np.isfinite(ph) else np.nan)
    post = np.sqrt(sse / np.maximum(cnt[:, None], 1))

    # ── mixing ──
    by = {split_name(n): i for i, n in enumerate(names)}
    pairs = {"within": [], "cross": []}
    for base in sorted({split_name(n)[0] for n in names}):
        for (da, db), grp in ((("forwards", "left"), "within"), (("backwards", "right"), "within"),
                              (("forwards", "right"), "cross"), (("backwards", "left"), "cross")):
            if (base, da) in by and (base, db) in by:
                pairs[grp].append((by[(base, da)], by[(base, db)]))
    mix = {}
    for grp, plist in pairs.items():
        cases = [(a, b, w) for a, b in plist for w in args.mix_weights]
        if not cases:
            continue
        gv = torch.zeros(warm + n_steps, len(cases), Mx)
        for i, (a, b, w) in enumerate(cases):
            gv[:, i, a], gv[:, i, b] = w, 1.0 - w
        out = run(t0 - warm, warm + n_steps, gv)[warm:]
        per = []
        for i, (a, b, w) in enumerate(cases):
            blend = w * true_w[:, a] + (1.0 - w) * true_w[:, b]
            r = np.sqrt(((out[v, i] - blend[v]) ** 2).mean(0))                    # (J,)
            per.append({"a": names[a], "b": names[b], "w": w, "rmse": float(r.mean()),
                        **{t: float(r[kind == k].mean()) for k, t in enumerate(types)}})
        mix[grp] = {"cases": per, "rmse": stats([p["rmse"] for p in per]),
                    **{t: stats([p[t] for p in per]) for t in types}}

    # ── timing layer: rate alignment and per-channel pass fractions ──
    t_lo = int(onsets[onsets >= int(4 * P)][0])
    t_hi = int(min(T_all, t_lo + args.align_cycles * P))
    aw = slice(t_lo, t_hi)
    ok = np.isfinite(phase)
    ctx = rate_context(spikes[aw], model.tau_drive, float(getattr(model, "thresh", 1.0)))
    G = int(model.G)
    align = np.full((M, G), np.nan)
    passf = np.full((M, G, model.n_neurons), np.nan)
    cpg_n = spikes[aw].sum(0)                                                  # (N,)
    xs = torch.tensor(spikes[:t_hi]).unsqueeze(1).to(device)
    for gi in range(M):
        d = model.drive_spikes_only(xs, torch.full((t_hi, 1), gi, dtype=torch.long,
                                                   device=device))[:, 0].cpu().numpy()
        coll = (d.sum(axis=2) > 0).astype(np.float32)                          # (L, G)
        passf[gi] = d[aw].sum(0) / np.maximum(cpg_n[None], 1)
        for g in range(G):
            align[gi, g] = alignment_rate(coll[aw, g], tables[gi], model.group_cols[g],
                                          np.asarray(phase[aw], dtype=np.float64),
                                          phase_zero, ctx, ok[aw])
    dist = {"within": [], "between": []}
    for i in range(M):
        for j in range(i + 1, M):
            (bi, di), (bj, dj) = split_name(names[i]), split_name(names[j])
            if bi != bj:
                continue
            same = ({di, dj} <= ORDER_A) or ({di, dj} <= ORDER_B)
            dist["within" if same else "between"].append(
                float(np.nanmean(np.abs(passf[i] - passf[j]))))

    # ── size and training ──
    alloc = int(sum(p.numel() for p in model.parameters()))
    Hg, Ho, C, N = int(model.Hg), int(model.Ho), int(model.C), int(model.n_neurons)
    shared = G * N * Hg + G * Hg * Hg + G * Hg * Ho + G * Ho * C + G * C + 4 * G * Hg + G * Ho
    gait_dep = M * (G * N + 2 * G * Hg + (G * Ho if getattr(model, "readout_gait_bias", True)
                                          else 0))
    hist = find_key(cfg, "history") or {}
    secs = hist.get("sec") or []

    order = sorted(range(M), key=lambda i: (split_name(names[i])[0] != "tripod",
                                            split_name(names[i])[0],
                                            DIRS.index(split_name(names[i])[1])))
    return {
        "run": {"model_dir": str(model_dir), "ckpt": args.ckpt, "arch": arch,
                "period_steps": float(P), "gaits": names, "t_eval": int(t0)},
        "size": {"G": G, "N": N, "H": Hg, "Ho": Ho, "C": C, "gaits_trained": M,
                 "gait_slots": Mx, "neurons": G * (N + 2 * Hg + Ho),
                 "params_allocated": alloc, "params_used": shared + gait_dep,
                 "params_shared": shared, "params_gait_dependent": gait_dep},
        "training": {"epochs": find_key(cfg, "epochs_completed"),
                     "best_val_mse": find_key(cfg, "best_val_mse"),
                     "gpu": find_key(cfg, "cuda_device"),
                     "wall_clock_h": float(sum(secs) / 3600.0) if secs else None},
        "steady": {
            "order": [names[i] for i in order],
            "rmse_deg": rmse.tolist(), "mae_deg": mae.tolist(),
            "rmse_all": float(rmse.mean()), "mae_all": float(mae.mean()),
            "rmse_pct_of_range": float(100 * (rmse / np.maximum(rng, 1e-9)[None]).mean()),
            "range_of_motion_deg": [float(rng.min()), float(rng.max())],
            "rmse_by_type": {t: float(rmse[:, kind == k].mean()) for k, t in enumerate(types)},
            "rmse_by_gait": {names[i]: float(rmse[i].mean()) for i in range(M)},
            "spread_across_gaits": float(rmse.mean(1).max() - rmse.mean(1).min()),
            "least_accurate": names[int(rmse.mean(1).argmax())],
            "config_per_joint_rmse_deg": cfg.get("per_joint_rmse_deg")},
        "post_switch": {"window_steps": args.settle, "phases": K,
                        "rmse_by_gait": {names[i]: float(post[i].mean()) for i in range(M)},
                        "rmse_by_gait_type": {names[i]: [float(post[i, kind == k].mean())
                                                         for k in range(per_leg)]
                                              for i in range(M)},
                        "rmse_all": float(post.mean())},
        "transitions": {"pairs": M * (M - 1), "phases": K, "window_steps": W,
                        "threshold_deg": args.settle_deg,
                        **{f"settle_steps_{agg}": stats(s) for agg, s in settle.items()},
                        **{f"settle_cycles_{agg}": stats(np.asarray(s, float) / P)
                           for agg, s in settle.items()},
                        **{f"unsettled_{agg}": int(np.isnan(np.asarray(s, float)).sum())
                           for agg, s in settle.items()},
                        "peak_deviation_deg": stats(peak),
                        "fixed_phase_wait_cycles": stats(wait)},
        "mixing": {"weights": list(args.mix_weights), **mix},
        "alignment_rate": {"by_gait": {names[i]: align[i].tolist() for i in range(M)},
                           "overall": stats(align), "cycles": args.align_cycles},
        "timing_pass_distance": {k: stats(x) for k, x in dist.items()},
        "_types": types, "_order": order, "_names": names,
        "_bytype": [[float(rmse[i, kind == k].mean()) for k in range(per_leg)] for i in range(M)],
    }


def fmt(s, key="mean", nd=2):
    return "--" if not s or s.get("n", 1) == 0 or key not in s else f"{s[key]:.{nd}f}"


def markdown(r):
    names, order, types = r["_names"], r["_order"], r["_types"]
    st, ps, tr, sz = r["steady"], r["post_switch"], r["transitions"], r["size"]
    L = [f"# Paper numbers: {r['run']['model_dir']} ({r['run']['ckpt']})", "",
         f"arch {r['run']['arch']}, period {r['run']['period_steps']:.1f} steps, "
         f"{sz['gaits_trained']} gaits, G={sz['G']} N={sz['N']} H={sz['H']} Ho={sz['Ho']}", "",
         "## Size and training", "",
         f"- neurons {sz['neurons']}; parameters used {sz['params_used']:,} "
         f"({sz['params_gait_dependent']:,} gait-dependent), allocated {sz['params_allocated']:,}",
         f"- epochs {r['training']['epochs']}, best val MSE {r['training']['best_val_mse']}, "
         f"GPU {r['training']['gpu']}, wall-clock {r['training']['wall_clock_h']} h", "",
         "## Steady state (free-running)", "",
         f"- RMSE {st['rmse_all']:.3f} deg, MAE {st['mae_all']:.3f} deg, "
         f"{st['rmse_pct_of_range']:.2f}% of each joint's range",
         f"- ranges of motion {st['range_of_motion_deg'][0]:.1f}-{st['range_of_motion_deg'][1]:.1f} deg",
         "- RMSE by joint type: " + ", ".join(f"{t} {v:.3f}" for t, v in st["rmse_by_type"].items()),
         f"- spread across gaits {st['spread_across_gaits']:.3f} deg; least accurate "
         f"{label(st['least_accurate'])}", "",
         "## Switching", "",
         f"- post-switch RMSE ({ps['window_steps']} steps, {ps['phases']} phases): "
         f"{ps['rmse_all']:.3f} deg"]
    for agg in ("max", "mean"):
        s, c = tr[f"settle_steps_{agg}"], tr[f"settle_cycles_{agg}"]
        L.append(f"- settling below {tr['threshold_deg']} deg, error = {agg} over joints: median "
                 f"{fmt(s, 'median', 1)} steps ({fmt(c, 'median', 3)} cycles), IQR "
                 f"{fmt(s, 'q25', 1)}-{fmt(s, 'q75', 1)}, range {fmt(s, 'min', 0)}-"
                 f"{fmt(s, 'max', 0)}; unsettled {tr[f'unsettled_{agg}']} of "
                 f"{tr['pairs'] * tr['phases']}")
    L += [f"- peak deviation: median {fmt(tr['peak_deviation_deg'], 'median')} deg, max "
          f"{fmt(tr['peak_deviation_deg'], 'max')} deg",
          f"- fixed-phase controller wait: mean {fmt(tr['fixed_phase_wait_cycles'], 'mean', 3)} "
          f"cycles", "", "## Mixing (network vs table blend)", ""]
    for grp in ("within", "cross"):
        mx = r["mixing"].get(grp)
        if mx:
            L.append(f"- {grp} footfall order: RMSE {fmt(mx['rmse'])} +/- {fmt(mx['rmse'], 'sd')} "
                     f"deg (n={mx['rmse']['n']}); " +
                     ", ".join(f"{t} {fmt(mx[t])}" for t in types))
    al, td = r["alignment_rate"], r["timing_pass_distance"]
    L += ["", "## Timing layer", "",
          f"- rate alignment: mean {fmt(al['overall'], 'mean', 3)}, range "
          f"{fmt(al['overall'], 'min', 3)}-{fmt(al['overall'], 'max', 3)} over sub-networks x gaits",
          f"- pass-fraction distance: within footfall order {fmt(td['within'], 'mean', 3)}, "
          f"between {fmt(td['between'], 'mean', 3)}", "",
          "| Gait | " + " | ".join(t.capitalize() for t in types) + " | All | Post-switch | Align |",
          "|---" * (len(types) + 4) + "|"]
    for i in order:
        n = names[i]
        L.append(f"| {label(n)} | " + " | ".join(f"{x:.2f}" for x in r["_bytype"][i]) +
                 f" | {st['rmse_by_gait'][n]:.2f} | {ps['rmse_by_gait'][n]:.2f} | "
                 f"{np.nanmean(al['by_gait'][n]):.2f} |")
    L += ["", "## LaTeX (Table tab:accuracy)", "", "```latex", latex(r), "```", ""]
    return "\n".join(L)


def latex(r):
    names, order, types = r["_names"], r["_order"], r["_types"]
    st, ps = r["steady"], r["post_switch"]
    head = " & ".join(["Gait"] + [f"{t.capitalize()} ($^\\circ$)" for t in types]
                      + ["All joints ($^\\circ$)", "Post-switch\\footnotemark[1] ($^\\circ$)"])
    rows = [" & ".join([label(names[i])] + [f"{x:.2f}" for x in r["_bytype"][i]]
                       + [f"{st['rmse_by_gait'][names[i]]:.2f}",
                          f"{ps['rmse_by_gait'][names[i]]:.2f}"]) + " \\\\" for i in order]
    allrow = " & ".join(["All gaits"] + [f"{st['rmse_by_type'][t]:.2f}" for t in types]
                        + [f"{st['rmse_all']:.2f}", f"{ps['rmse_all']:.2f}"]) + " \\\\"
    return "\n".join(
        ["\\begin{table}[h]", "\\caption{Free-running joint-angle RMSE per gait}\\label{tab:accuracy}",
         f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}l{'c' * (len(types) + 2)}}}",
         "\\toprule%", head + " \\\\", "\\midrule", *rows, "\\midrule", allrow, "\\botrule",
         "\\end{tabular*}",
         f"\\footnotetext[1]{{Over the {ps['window_steps']} timesteps after a switch into the gait, "
         f"averaged over all source gaits and {ps['phases']} switch phases (Methods).}}",
         "\\end{table}"])


COMPARE = [("neurons", lambda r: r["size"]["neurons"], "{:,}"),
           ("params used", lambda r: r["size"]["params_used"], "{:,}"),
           ("RMSE (deg)", lambda r: r["steady"]["rmse_all"], "{:.3f}"),
           ("MAE (deg)", lambda r: r["steady"]["mae_all"], "{:.3f}"),
           ("% of range", lambda r: r["steady"]["rmse_pct_of_range"], "{:.2f}"),
           ("post-switch RMSE", lambda r: r["post_switch"]["rmse_all"], "{:.3f}"),
           ("settle median, max-agg (steps)",
            lambda r: r["transitions"]["settle_steps_max"].get("median", np.nan), "{:.1f}"),
           ("settle median, mean-agg (steps)",
            lambda r: r["transitions"]["settle_steps_mean"].get("median", np.nan), "{:.1f}"),
           ("unsettled (max-agg)", lambda r: r["transitions"]["unsettled_max"], "{}"),
           ("peak deviation median",
            lambda r: r["transitions"]["peak_deviation_deg"].get("median", np.nan), "{:.2f}"),
           ("mix within vs blend",
            lambda r: r["mixing"].get("within", {}).get("rmse", {}).get("mean", np.nan), "{:.2f}"),
           ("mix cross vs blend",
            lambda r: r["mixing"].get("cross", {}).get("rmse", {}).get("mean", np.nan), "{:.2f}"),
           ("rate alignment mean",
            lambda r: r["alignment_rate"]["overall"].get("mean", np.nan), "{:.3f}"),
           ("pass distance within",
            lambda r: r["timing_pass_distance"]["within"].get("mean", np.nan), "{:.3f}"),
           ("pass distance between",
            lambda r: r["timing_pass_distance"]["between"].get("mean", np.nan), "{:.3f}"),
           ("wall-clock (h)", lambda r: r["training"]["wall_clock_h"] or np.nan, "{:.2f}")]


def main():
    ap = argparse.ArgumentParser(description="Numbers for the paper.")
    ap.add_argument("--model_dir", type=str, nargs="+", required=True)
    ap.add_argument("--ckpt", type=str, default="best_model.pt")
    ap.add_argument("--cfg", type=str, default="cpg_lif_snn_config.json")
    ap.add_argument("--gaits_dir", type=str, default="../gaits")
    ap.add_argument("--cycles", type=float, default=4.0)
    ap.add_argument("--switch_phases", type=int, default=12)
    ap.add_argument("--settle", type=int, default=100, help="Post-switch RMSE window, steps.")
    ap.add_argument("--settle_cycles", type=float, default=2.0,
                    help="Window for settling time and peak deviation, cycles.")
    ap.add_argument("--settle_deg", type=float, default=5.0)
    ap.add_argument("--mix_weights", type=float, nargs="+", default=[1 / 3, 0.5, 2 / 3])
    ap.add_argument("--align_cycles", type=float, default=3.0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    for md in args.model_dir:
        model_dir = find_run_dir(this_file_dir, md)
        print(f"Measuring {model_dir} ...")
        r = measure(model_dir, args, device)
        results.append(r)
        sfx = "" if Path(args.ckpt).name == "best_model.pt" else f"_{Path(args.ckpt).stem}"
        out_json = Path(model_dir, f"paper_numbers{sfx}.json")
        out_md = Path(model_dir, f"paper_numbers{sfx}.md")
        out_json.write_text(json.dumps({k: v for k, v in r.items() if not k.startswith("_")},
                                       indent=1))
        out_md.write_text(markdown(r))
        print(markdown(r))
        print(f"  wrote {out_json}\n  wrote {out_md}\n")

    if len(results) > 1:
        tags = [Path(r["run"]["model_dir"]).name for r in results]
        lines = ["| Metric | " + " | ".join(tags) + " |", "|---" * (len(tags) + 1) + "|"]
        for name, get, f in COMPARE:
            vals = []
            for r in results:
                try:
                    x = get(r)
                    vals.append(f.format(x) if x is not None else "--")
                except (KeyError, TypeError, ValueError):
                    vals.append("--")
            lines.append(f"| {name} | " + " | ".join(vals) + " |")
        text = "\n".join(lines)
        print(text)
        p = outputs_path(this_file_dir, "paper_numbers_compare.md")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n")
        print(f"  wrote {p}")


if __name__ == "__main__":
    main()