"""
Parameter sweep over train.py: one training run per combination of the varied args, the fixed
args held constant, run as parallel processes packed onto one GPU.

Usage
    python sweep.py --name lam --fixed "--n_cpg_neurons 18 --fake_cpg 1 --drive_source cpg_lif" \\
        --vary drive_lambda=1e-3,3e-3,1e-2 --vary seed=1,2,3
    python sweep.py --spec my_sweep.json          # {"name", "fixed", "vary"}; see load_spec
    python sweep.py ... --dry_run                 # print the plan, launch nothing

Layout: outputs/zsweeps/<name>/
    sweep.json         the spec, per-signature GPU estimates, and per run: params, command,
                       status, return code, start/end time
    runs.csv           one row per run: varied values, status, minutes, and results scraped
                       from each finished run's config (epochs, best val loss, mean RMSE)
    NNN_<arg>=<v>__<arg>=<v>/   each run's own out_dir (metrics.csv, model/, figures) plus
                       train.log, its stdout and stderr
    results/           written when the sweep finishes (build_results, below; it imports torch
                       itself, so the scheduler does not need it): summary.csv (per run: RMSE
                       overall and per gait, velocity / corner / rate alignment per gait,
                       n_params) and reconstructions.png (a row per run: the same random gait
                       and coxa / femur / tibia for every run, with their spike carpets).
                       --results_only rebuilds it; --no_results skips it.

GPU packing (a basic memory estimate). Runs are grouped by their RESOURCE signature: the varied
args that can change memory or compute (any arg not in SAFE_ARGS). The first run of a signature is
a probe: it starts with the GPU to itself, and after its first epoch completes its memory (above
the idle baseline) is sampled for --probe_seconds; the peak times --mem_margin is the estimate. The
rest of that signature then run as a rolling pool, a new run starting whenever one finishes, while
the summed estimates stay under --target of GPU memory and live free memory confirms it, up to
--max_parallel. A new signature waits for the GPU to drain before its probe. --per_run_mem_mb
skips probing. Memory is the only limit: processes on one GPU are time-sliced, so once it is busy
~100% of the time more runs mostly slow each other down. The status header's "busy" and "ep/min
total" show that; if ep/min total stops rising as runs are added, lower --max_parallel.

Ctrl+C (or SIGTERM) stops launching and sends SIGINT to the running runs, which train.py treats
as a normal finish (they are marked stopped_early); a second one kills them. Re-running the same
command resumes: only runs that completed every requested epoch are skipped.
"""
import argparse
import ast
import csv
import datetime
import difflib
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

this_file_dir = os.path.dirname(os.path.abspath(__file__))

# Varied args that cannot change a run's GPU memory or compute per step (loss weights, schedules,
# seeds, init ranges, logging). Anything else gets its own probe per distinct value, which is
# safe but costs one probe. Extend as needed.
SAFE_ARGS = {
    "drive_lambda", "drive_penalty", "spike_stats_lambda", "spike_objective", "min_count_floor",
    "min_count_floor_weight", "lambda_hold", "lambda_warmup", "lr", "seed", "epochs",
    "grad_clip", "slope", "timing_slope", "tau_min", "tau_max", "tau_timing_max",
    "tau_readout_max", "tau_syn_max", "film_mode", "gate_mode", "bias_mode", "hidden_reset",
    "timing_reset", "calibrate_gains", "calibrate_per_gait", "reinit_dead_after", "sat_scale",
    "readout_gait_bias", "shared_readout_tau", "sub_film", "save_model_every", "timing_log_every", "log_every",
    "visualize", "export_onnx", "align_vel_tau", "align_cor_tau", "recon_cycles",
}


# ── spec ──────────────────────────────────────────────────────────────
def train_flags(*paths):
    """{name: kind} for every train.py flag (kind: 'value' | 'switch' | 'multi'), read from the
    source so a typo fails here, not N runs later. Includes the generated --cpg_<name> flags."""
    src = "\n".join(Path(p).read_text() for p in paths); tree = ast.parse(src); flags = {}
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
                and n.args and isinstance(n.args[0], ast.Constant) and str(n.args[0].value).startswith("--")):
            kw = {k.arg: k.value for k in n.keywords}
            act = kw.get("action")
            kind = ("switch" if isinstance(act, ast.Constant) and act.value == "store_true"
                    else "multi" if "nargs" in kw else "value")
            flags[n.args[0].value[2:]] = kind
    if "CPG_PARAMS = {" in src:
        blk = src[src.index("CPG_PARAMS = {"):]
        blk = blk[:blk.index("\n}") + 2]
        for name in re.findall(r'^\s+"([a-z_]+)":\s+\(', blk, re.M):
            flags[f"cpg_{name}"] = "value"
    return flags


def check_name(name, flags, where):
    if name not in flags:
        close = difflib.get_close_matches(name, flags, n=3, cutoff=0.5)
        hint = f" Did you mean {', '.join('--' + c for c in close)}?" if close else ""
        raise SystemExit(f"{where}: train.py has no --{name}.{hint}")


def load_spec(args, flags):
    """(name, fixed_tokens, vary) from --spec JSON and/or the CLI (CLI wins).
    JSON: {"name": str, "fixed": "--a 1 --b 2" | ["--a", "1"] | {"a": 1}, "vary": {"arg": [values]}}."""
    spec = {}
    if args.spec:
        p = Path(this_file_dir, args.spec)            # relative to this file; absolute paths as given
        if not p.exists():
            raise SystemExit(f"--spec: {p} not found (relative paths resolve from {this_file_dir})")
        spec = json.loads(p.read_text())
    name = args.name or spec.get("name")
    if not name:
        raise SystemExit("Give the sweep a --name (or a \"name\" in --spec).")
    fixed = spec.get("fixed", [])
    if isinstance(fixed, dict):
        fixed = [t for k, v in fixed.items() for t in (f"--{k}", str(v))]
    elif isinstance(fixed, str):
        fixed = shlex.split(fixed)
    fixed = list(fixed) + (shlex.split(args.fixed) if args.fixed else [])
    vary = {k.lstrip("-"): list(v) for k, v in spec.get("vary", {}).items()}
    for item in args.vary or []:
        if "=" not in item:
            raise SystemExit(f"--vary {item!r}: expected name=v1,v2,...")
        k, vals = item.split("=", 1)
        vary[k.lstrip("-")] = [v.strip() for v in vals.split(",") if v.strip()]
    fixed_names = [t[2:] for t in fixed if t.startswith("--")]
    for k in fixed_names:
        check_name(k, flags, "--fixed")
    for k, vals in vary.items():
        check_name(k, flags, "--vary")
        if not vals:
            raise SystemExit(f"--vary {k}: no values")
        if k in fixed_names:
            raise SystemExit(f"--{k} is both fixed and varied")
    for k in ("out_dir",):
        if k in fixed_names or k in vary:
            raise SystemExit(f"--{k} is set by the sweep; remove it")
    return name, fixed, vary


def tokens(name, value, kind):
    if kind == "switch":
        return [f"--{name}"] if str(value).lower() in ("1", "true", "yes", "on") else []
    if kind == "multi":
        vals = value if isinstance(value, list) else shlex.split(str(value))
        return [f"--{name}", *map(str, vals)]
    return [f"--{name}", str(value)]


def plan_runs(vary):
    """All combinations, in the order given, grouped by resource signature (first-seen order)."""
    keys = list(vary)
    combos = list(itertools.product(*(vary[k] for k in keys))) if keys else [()]
    runs = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        label = "__".join(f"{k}={re.sub(r'[^A-Za-z0-9.+-]', '-', str(v))}" for k, v in params.items())
        sig = json.dumps(sorted((k, str(v)) for k, v in params.items() if k not in SAFE_ARGS))
        runs.append({"index": i, "name": f"{i:03d}_{label or 'base'}", "params": params, "sig": sig})
    order = {s: j for j, s in enumerate(dict.fromkeys(r["sig"] for r in runs))}
    return sorted(runs, key=lambda r: (order[r["sig"]], r["index"]))


# ── GPU ───────────────────────────────────────────────────────────────
class GPU:
    """nvidia-smi for one physical GPU; .ok is False when it is unavailable."""
    def __init__(self, index):
        self.index = index
        self.ok = shutil.which("nvidia-smi") is not None and self.query() is not None

    def query(self):
        """{util, mem, total} (%, MB, MB) or None. `util` is nvidia-smi's "Volatile GPU-Util":
        the fraction of TIME a kernel was running, not how much of the GPU it used, so it is
        displayed but never used for packing."""
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", str(self.index),
                 "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
            f = [x.strip() for x in out.strip().splitlines()[0].split(",")]
            num = lambda x: float(x) if re.fullmatch(r"[\d.]+", x) else None
            q = dict(zip(("util", "mem", "total"), map(num, f)))
            return q if q["mem"] is not None and q["total"] is not None else None
        except Exception:
            return None


# ── bookkeeping ───────────────────────────────────────────────────────
def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=2)); os.replace(tmp, path)


def scrape(run_dir):
    """Result fields from a run's config; {} if it has none yet."""
    for p in (run_dir / "model" / "cpg_lif_snn_config.json", run_dir / "cpg_lif_snn_config.json"):
        if p.exists():
            try:
                c = json.loads(p.read_text())
            except ValueError:
                return {}
            tr = c.get("training", {}) or {}
            # (gaits, joints) nested list; flattened so the mean is over every gait and joint (a bare
            # sum() over the nested list raised TypeError). Older flat lists pass through unchanged.
            rm = [float(v) for row in (c.get("per_joint_rmse_deg") or [])
                  for v in (row if isinstance(row, list) else [row])]
            return {"config_status": c.get("status"), "epochs_completed": tr.get("epochs_completed"),
                    "epochs_requested": tr.get("epochs_requested"),
                    "best_val_mse": tr.get("best_val_mse"),
                    "rmse_mean_deg": (sum(rm) / len(rm)) if rm else None}
    return {}


def finished(run_dir):
    """Config says complete AND every requested epoch ran: train.py also writes "complete"
    after a Ctrl+C, which must not count as done."""
    r = scrape(run_dir)
    if r.get("config_status") != "complete":
        return False
    req, got = r.get("epochs_requested"), r.get("epochs_completed")
    return req is None or got is None or got >= req


def write_summary(root, manifest):
    keys = list(manifest["vary"])
    cols = ["index", "name", *keys, "status", "returncode", "minutes", "epochs_completed",
            "best_val_mse", "rmse_mean_deg"]
    with open(root / "runs.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for nm, r in sorted(manifest["runs"].items(), key=lambda kv: kv[1]["index"]):
            res = scrape(root / nm)
            mins = (round((datetime.datetime.fromisoformat(r["end"]) -
                           datetime.datetime.fromisoformat(r["start"])).total_seconds() / 60, 2)
                    if r.get("start") and r.get("end") else "")
            w.writerow([r["index"], nm, *[r["params"][k] for k in keys], r["status"],
                        r.get("returncode", ""), mins, *[res.get(k, "") for k in
                        ("epochs_completed", "best_val_mse", "rmse_mean_deg")]])


# ── live progress ─────────────────────────────────────────────────────
# Markers train.py (and the visualization it runs) prints; the LAST one in a run's log
# is its current stage.
STAGES = [
    (r"\[0/6\]", "loading gaits"), (r"\[1/6\]", "running CPG"), (r"\[2/6\]", "analyzing CPG"),
    (r"\[[34]/6\]", "preparing data"), (r"\[5/6\]", "building model"),
    (r"Calibrating timing-layer gains", "calibrating"),
    (r"Per-epoch metrics -> metrics\.csv", "training"),
    (r"\[6/6\]", "evaluating"), (r"\[7/7\]", "visualizing"), (r"\[([1-5])/5\]", "visualizing"),
    (r"(?m)^Done \u2014", "finishing"),
]
AFTER_TRAINING = {"evaluating", "visualizing", "finishing"}


def update_stage(p, log_path):
    """Read the new part of a run's log and advance p["stage"] (and p["vis"], the k of k/5)."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(p["offset"]); new = fh.read().decode("utf-8", "replace"); p["offset"] = fh.tell()
    except OSError:
        return
    text = p["tail"] + new; p["tail"] = text[-300:]           # a marker may straddle two reads
    best = None
    for pat, stage in STAGES:
        for m in re.finditer(pat, text):
            if best is None or m.start() >= best[0]:
                best = (m.start(), stage, m.group(1) if m.groups() else None)
    if best:
        p["stage"] = best[1]
        if best[2]:
            p["vis"] = best[2]
        if best[1] == "training" and p["t_train"] is None:
            p["t_train"] = time.time()


def metrics_rows(p, path):
    """Epochs logged so far: rows of metrics.csv (re-counted only when the file grows)."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0
    if size != p["msize"]:
        with open(path, "rb") as fh:
            p["mrows"] = max(fh.read().count(b"\n") - 1, 0)
        p["msize"] = size
    return p["mrows"]


def hms(sec):
    sec = int(max(sec, 0)); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class Display:
    """A block of status lines redrawn in place on a terminal (ANSI cursor-up + clear), with
    event messages printed above it. When stdout is not a terminal (a log file), the block is
    printed every `every` seconds instead, without escape codes."""
    def __init__(self, mode, every):
        self.live = mode == "on" or (mode == "auto" and sys.stdout.isatty())
        self.every, self.h, self.lines, self.t_last = every, 0, [], 0.0
        utf = "utf" in (sys.stdout.encoding or "").lower()
        self.full, self.empty = ("\u2588", "\u2591") if utf else ("#", "-")

    def bar(self, frac, n=20):
        k = int(round(max(0.0, min(1.0, frac)) * n))
        return self.full * k + self.empty * (n - k)

    def _clear(self):
        if self.h:
            sys.stdout.write(f"\x1b[{self.h}A\r\x1b[J"); self.h = 0

    def _draw(self):
        w = max(shutil.get_terminal_size((120, 24)).columns - 1, 20)
        for line in self.lines:                     # never wrap: wrapping breaks the redraw
            sys.stdout.write(line[:w] + "\n")
        self.h = len(self.lines)

    def log(self, msg):
        if self.live:
            self._clear(); sys.stdout.write(f"{msg}\n"); self._draw()
        else:
            sys.stdout.write(f"{msg}\n")
        sys.stdout.flush()

    def update(self, lines):
        self.lines = lines
        if self.live:
            self._clear(); self._draw()
        elif lines and time.time() - self.t_last >= self.every:
            self.t_last = time.time(); sys.stdout.write("\n".join([f"[{now()}]"] + lines) + "\n")
        sys.stdout.flush()

    def close(self):
        if self.live:
            self._clear()
        self.lines = []; sys.stdout.flush()


# ── sweep results ─────────────────────────────────────────────────────
# Runs only when a sweep finishes (or under --results_only). numpy, matplotlib, torch and the
# submodules are imported INSIDE these functions, so the scheduler above, --dry_run and --help
# still work without torch. The submodules are used as a library (load_run, the CPG replay,
# the predictors, and run_visualization to fill in a run that skipped its own); nothing in them
# knows about sweeps.
RESULTS_CFG = "cpg_lif_snn_config.json"
RESULTS_WARM_CYCLES = 4.0        # free-run cycles discarded before the plotted window (as visualize.py)


def _carpet_trains(model, spikes, gi, device):
    """Per-step input spikes of every sub-network for one gait, from step 0: (L, G, C) drive-LIF
    spikes (cpg_lif / neuromod_grouped), (L, n_timing) timing-unit spikes (timing drive), or
    None (dense, or plain cpg, which has no spikes)."""
    import torch
    from submodules.analysis import timing_raster
    if getattr(model, "drive_lif", False):
        x = torch.as_tensor(spikes, dtype=torch.float32, device=device).unsqueeze(1)
        g = torch.full((x.shape[0], 1), int(gi), dtype=torch.long, device=device)
        with torch.no_grad():
            return model.drive_spikes_only(x, g)[:, 0].cpu().numpy()
    if getattr(model, "uses_timing", False) and hasattr(model, "timing_only"):
        return timing_raster(model, spikes, gi, device)
    return None


def _results_run(run_dir, ckpt, sel, opts, device):
    """Load one run and return (cfg, gait names, its traces for the figure, sel). `sel` is drawn
    from the FIRST run that loads and reused for every later run, by gait name and output
    column, so all rows of the figure show the same joints."""
    import numpy as np
    import torch
    from submodules.analysis import gt_degrees, predict_and_membranes
    from submodules.common import cfg_get, joint_type_names
    from submodules.cpg import replay_from_restart, restart_at_or_after
    from submodules.data import (GAIT_FILES_BY_N, default_leg_layout, load_gait_tables,
                                 upsample_gait_tables)
    from submodules.run_io import load_run

    cfg, model, arch = load_run(run_dir, ckpt, RESULTS_CFG, device)
    gait_files = cfg_get(cfg, "gait_files") or GAIT_FILES_BY_N.get(
        int(cfg_get(cfg, "n_cpg_neurons", 4)))
    tables_orig, names = load_gait_tables(gait_files, Path(this_file_dir, opts["gaits_dir"]))
    n_joints = int(tables_orig[0].shape[1])
    cfg_legs, mgroups = cfg_get(cfg, "leg_cols"), getattr(model, "group_cols", None)
    leg_cols = ([list(c) for c in cfg_legs] if cfg_legs else
                [list(c) for c in mgroups] if mgroups is not None else
                [list(c) for c in default_leg_layout(
                    int(cfg_get(cfg, "n_cpg_neurons", 0) or 0), n_joints)[1]])
    if sel is None:
        rng = np.random.default_rng(opts["seed"])
        gname = names[int(rng.integers(len(names)))]
        jt = joint_type_names(len(leg_cols[0]))
        joints = []
        for k in range(len(leg_cols[0])):
            leg = int(rng.integers(len(leg_cols)))
            joints.append((jt[k], leg, int(leg_cols[leg][k])))
        sel = {"gait": gname, "joints": joints}
        print(f"  figure selection (seed {opts['seed']}): gait {gname}, "
              + ", ".join(f"{t} leg {l} col {c}" for t, l, c in joints))
    if sel["gait"] not in names or any(c >= n_joints for _, _, c in sel["joints"]):
        return cfg, names, {"note": f"no {sel['gait']} gait / those columns in this run"}, sel
    gi = names.index(sel["gait"])

    tgt_range = (float(cfg_get(cfg, "global_min", -124.0)),
                 float(cfg_get(cfg, "global_max", 124.0)))
    phase_zero = float(cfg_get(cfg, "phase_zero", 0.0))
    tables, _ = upsample_gait_tables(
        tables_orig, names, int(cfg_get(cfg, "target_rows",
                                        max(t.shape[0] for t in tables_orig))), verbose=False)
    period_hint = float(cfg_get(cfg, "cpg_period_steps", 254.0))
    # Cropped so step 0 is a gait-table restart (see replay_from_restart).
    spikes, onsets, period, phase, _, restarts = replay_from_restart(
        cfg, int((opts["warm"] + opts["cycles"] + 1.5) * period_hint) + 400, phase_zero)
    # Same window convention as visualize.py: warm-up discarded, start on a table restart.
    warm = int(opts["warm"] * period)
    t_lo = restart_at_or_after(restarts, warm)
    t_hi = int(min(len(spikes), t_lo + round(opts["cycles"] * period)))
    gt = gt_degrees(tables, phase, gi, phase_zero)[t_lo:t_hi]
    pred, _ = predict_and_membranes(model, spikes[:t_hi], gi, device, warm, tgt_range,
                                    keep_membranes=False)
    pred = np.asarray(pred)[t_lo - warm:t_hi - warm]
    car = _carpet_trains(model, spikes[:t_hi], gi, device)
    groups = [list(g) for g in (mgroups or [])]
    tmap = cfg_get(cfg, "timing_map")
    joints = []
    for _, _, col in sel["joints"]:
        g = next((i for i, gc in enumerate(groups) if col in gc), None)
        carpet, cpg_bg, lane = None, None, "lane"
        if car is not None and g is not None:
            if car.ndim == 3:                               # drive LIF: lane = CPG channel
                carpet, cpg_bg, lane = car[t_lo:t_hi, g], spikes[t_lo:t_hi], "CPG ch"
            elif tmap:                                      # timing drive: units feeding g
                carpet, lane = car[t_lo:t_hi][:, list(tmap[g])], "timing unit"
        e = pred[:, col] - gt[:, col]
        joints.append({"gt": gt[:, col], "pred": pred[:, col],
                       "rmse": float(np.sqrt(np.mean(e ** 2))), "carpet": carpet,
                       "cpg": cpg_bg, "lane_label": lane})
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cfg, names, {"joints": joints,
                        "onsets": [int(o) - t_lo for o in onsets if t_lo <= o < t_hi]}, sel


def _results_scores(run_dir, ckpt, cfg, gaits_dir):
    """(per-joint RMSE (gaits, joints) or None, {gait: (vel, cor, rate) means}) for one run, from
    the checkpoint its own end-of-run visualization used. Missing pieces are recomputed with
    run_visualization exactly as train.py runs it (writing into the run's own folders):
    --scores_only when only the alignment file is missing or predates the rate score, the
    full run (reconstruction included) when the RMSE is missing too."""
    import numpy as np
    from submodules.common import in_path
    rmse = cfg.get("per_joint_rmse_deg")
    if rmse is not None and (cfg.get("per_joint_rmse_ckpt") or "best_model.pt") != ckpt:
        rmse = None
    stem = Path(ckpt).stem
    adir = Path(run_dir) if ckpt == "best_model.pt" else Path(run_dir) / f"viz_{stem}"
    aname = "alignment_scores.csv" if ckpt == "best_model.pt" else f"alignment_scores_{stem}.csv"
    apath = in_path(adir, aname)
    has_rate = apath.exists() and "align_rate" in apath.read_text().split("\n", 1)[0]
    if rmse is None or not has_rate:
        from submodules.viz_pipeline import default_args, run_visualization
        print(f"  {Path(run_dir).name}: " + ("no RMSE for " + ckpt if rmse is None else
              "alignment scores missing or older than the rate score")
              + " -> running the visualization" + ("" if rmse is None else " (--scores_only)"))
        va = default_args(gaits_dir=gaits_dir, ckpt=ckpt, recon=1, scores_only=rmse is not None)
        got = run_visualization(run_dir, None, va)
        if rmse is None and got is not None:
            rmse = np.asarray(got).tolist()
        apath = in_path(adir, aname)
    align = {}
    if apath.exists():
        acc = {}
        with open(apath, newline="") as fh:
            for r in csv.DictReader(fh):
                d = acc.setdefault(r["gait"], ([], [], []))
                for lst, key in zip(d, ("align_velocity", "align_corner", "align_rate")):
                    try:
                        lst.append(float(r.get(key) or "nan"))
                    except ValueError:
                        lst.append(float("nan"))
        for g, d in acc.items():
            align[g] = tuple(float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                             for v in map(np.asarray, d))
    return (np.asarray(rmse, dtype=np.float64) if rmse is not None else None), align


def plot_results_recon(traces, sel, path, title, dpi=110):
    """reconstructions.png: one ROW per run, one column per selected joint (the same gait and
    joints for every run). Each cell is GT vs free-run prediction over a few cycles, with the
    timing spike carpet of the sub-network driving that joint underneath: under the drive LIF
    one lane per CPG channel, the unit's spikes in black over that channel's CPG spikes in gray
    (so a lane reads directly as "k of the burst's spikes passed"); under the timing drive one
    lane per timing unit feeding the sub-network. Dotted lines are cycle starts.
    traces: one entry per run, {"label", "note"} for a run that could not be drawn, else
            {"label", "onsets", "joints": [{"gt", "pred", "rmse", "carpet", "cpg", "lane_label"}]}.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    n, ncol = len(traces), len(sel["joints"])
    H = 2.7 * n + 1.0
    fig = plt.figure(figsize=(5.0 * ncol + 1.8, H))
    outer = gridspec.GridSpec(n, ncol, figure=fig, hspace=0.42, wspace=0.16, left=0.11,
                              right=0.99, top=1 - 0.75 / H, bottom=0.35 / H)
    for i, tr in enumerate(traces):
        for k, (jt, leg, col) in enumerate(sel["joints"]):
            sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i, k],
                                                   height_ratios=[2.2, 1.0], hspace=0.06)
            ax, axc = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            if i == 0:
                ax.set_title(f"{jt}  (leg {leg}, col {col})", fontsize=10, fontweight="bold")
            if k == 0:
                ax.set_ylabel(tr.get("label", "?"), fontsize=7.5, rotation=0, ha="right",
                              va="center", labelpad=6)
            j = tr["joints"][k] if tr.get("joints") else None
            if j is None:
                ax.text(0.5, 0.5, tr.get("note") or "not drawn", ha="center", va="center",
                        fontsize=8, color="0.4", transform=ax.transAxes)
                for a in (ax, axc):
                    a.set_xticks([]); a.set_yticks([])
                continue
            x = np.arange(len(j["gt"]))
            for o in tr["onsets"]:
                ax.axvline(o, color="0.6", ls=":", lw=0.8)
                axc.axvline(o, color="0.6", ls=":", lw=0.8)
            ax.plot(x, j["gt"], color="#457b9d", lw=1.6, label="GT")
            ax.plot(x, j["pred"], color="#e63946", lw=1.2, ls="--", label="pred")
            ax.text(0.01, 0.96, f"RMSE {j['rmse']:.2f}\u00b0", transform=ax.transAxes,
                    fontsize=7.5, va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            ax.set_xlim(0, len(x) - 1); ax.tick_params(labelsize=7, labelbottom=False)
            ax.grid(alpha=0.25)
            if i == 0 and k == ncol - 1:
                ax.legend(fontsize=7, loc="upper right", framealpha=0.85)
            car, cpg = j.get("carpet"), j.get("cpg")
            if car is None:
                axc.text(0.5, 0.5, "no timing layer", ha="center", va="center",
                         fontsize=7, color="0.4", transform=axc.transAxes)
            else:
                lanes = car.shape[1]
                for c in range(lanes):
                    if cpg is not None and c < cpg.shape[1]:
                        axc.vlines(np.flatnonzero(cpg[:, c] > 0), c - 0.38, c + 0.38,
                                   color="0.78", lw=0.6)
                    axc.vlines(np.flatnonzero(car[:, c] > 0), c - 0.42, c + 0.42,
                               color="black", lw=0.9)
                axc.set_ylim(-0.6, lanes - 0.4); axc.invert_yaxis()
                axc.set_yticks([0, lanes - 1] if lanes > 1 else [0])
                axc.set_ylabel(j.get("lane_label", "lane"), fontsize=7)
            axc.set_xlim(0, len(x) - 1); axc.tick_params(labelsize=7)
            if i == n - 1:
                axc.set_xlabel("timestep in window", fontsize=8)
    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.savefig(path, dpi=dpi); plt.close(fig)
    print(f"    [saved] {path}")


def build_results(root, fixed, seed=0, cycles=3.0):
    """<root>/results/ for a finished (or partly finished) sweep:
        summary.csv          one row per run: varied values, status, checkpoint, n_params,
                             epochs, best val MSE, RMSE overall and per gait, and the mean
                             velocity / corner / rate alignment per gait and overall (means
                             over sub-networks that fired)
        reconstructions.png  one row per run: a seeded random gait and one random leg each
                             for coxa, femur and tibia (the same draw for every run), a few
                             cycles of GT vs prediction with each joint's spike carpet
    RMSE and alignment come from the checkpoint each run's own visualization used
    (_results_scores); the figure replays that checkpoint. Runs without a checkpoint get a
    row with their status and blank results. `fixed` is the sweep's fixed args, for its
    --gaits_dir (train.py's default otherwise).
    """
    import matplotlib
    matplotlib.use("Agg")                    # before any submodule imports pyplot
    import numpy as np
    import torch
    from submodules.common import cfg_get, in_path

    gaits_dir = fixed[fixed.index("--gaits_dir") + 1] if "--gaits_dir" in fixed else "../gaits"
    opts = {"gaits_dir": gaits_dir, "seed": seed, "cycles": cycles, "warm": RESULTS_WARM_CYCLES}
    manifest = json.loads((root / "sweep.json").read_text())
    keys = list(manifest.get("vary", {}))
    runs = sorted(manifest["runs"].items(), key=lambda kv: kv[1]["index"])
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Sweep results: {root}  ({len(runs)} runs, device {device})\nOutput       : {res_dir}\n")

    sel, rows, traces, gaits = None, [], [], []
    for nm, r in runs:
        run_dir = root / nm
        row = {"index": r["index"], "name": nm, **{k: r["params"].get(k, "") for k in keys},
               "status": r.get("status", "")}
        label = f"{r['index']:03d}\n" + "\n".join(f"{k}={r['params'].get(k)}" for k in keys)
        cfg_p = in_path(run_dir, RESULTS_CFG)
        cfg0 = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        ckpt = cfg0.get("per_joint_rmse_ckpt") or "best_model.pt"
        if not in_path(run_dir, ckpt).exists():
            ckpt = "best_model.pt"
        if not cfg0 or not in_path(run_dir, ckpt).exists():
            print(f"  {nm}: no config or checkpoint ({row['status']}), skipped")
            rows.append(row); traces.append({"label": label, "note": f"{row['status']}: no checkpoint"})
            continue
        print(f"\n── {nm}  ({ckpt}) ──")
        try:
            cfg, names, tr, sel = _results_run(run_dir, ckpt, sel, opts, device)
            rmse, align = _results_scores(run_dir, ckpt, cfg, gaits_dir)
        except Exception as e:                       # one broken run must not lose the rest
            print(f"  {nm}: FAILED ({type(e).__name__}: {e})")
            rows.append({**row, "ckpt": ckpt})
            traces.append({"label": label, "note": f"failed: {type(e).__name__}"})
            continue
        tr["label"] = label; traces.append(tr)
        gaits += [g for g in names if g not in gaits]
        trn = cfg.get("training", {}) or {}
        row.update(ckpt=ckpt, n_params=cfg_get(cfg, "n_params", ""),
                   epochs_completed=trn.get("epochs_completed", ""),
                   best_val_mse=trn.get("best_val_mse", ""))
        if rmse is not None and rmse.ndim == 2:
            row["rmse_mean"] = float(np.mean(rmse))
            for g, v in zip(names, rmse):
                row[f"rmse_{g}"] = float(np.mean(v))
        allv = {"avel": [], "acor": [], "arate": []}
        for g, trip in align.items():
            for (key, lst), v in zip(allv.items(), trip):
                row[f"{key}_{g}"] = v
                lst.append(v)
        for key, lst in allv.items():
            f = [v for v in lst if np.isfinite(v)]
            row[f"{key}_mean"] = float(np.mean(f)) if f else float("nan")
        rows.append(row)

    cols = (["index", "name", *keys, "status", "ckpt", "n_params", "epochs_completed",
             "best_val_mse", "rmse_mean"] + [f"rmse_{g}" for g in gaits]
            + [f"{k}_{g}" for k in ("avel", "acor", "arate") for g in gaits]
            + ["avel_mean", "acor_mean", "arate_mean"])
    fmt = lambda v: (f"{v:.4f}" if isinstance(v, float) and np.isfinite(v) else
                     "" if isinstance(v, float) else v)
    p = res_dir / "summary.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for row in rows:
            w.writerow([fmt(row.get(c, "")) for c in cols])
    print(f"\n    [saved] {p}")
    if sel is None:
        print("  no run could be loaded: no figure")
        return
    title = (f"Sweep {root.name}: {sel['gait']} free-run, {cycles:g} cycles after "
             f"{RESULTS_WARM_CYCLES:g} warm-up (selection seed {seed});  carpet: the joint's "
             f"sub-network input spikes (black) over its CPG channels (gray)")
    plot_results_recon(traces, sel, res_dir / "reconstructions.png", title)


# ── main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", help="Sweep folder name under outputs/zsweeps/.")
    ap.add_argument("--spec", help="JSON spec with name / fixed / vary, relative to this file "
                                   "(CLI values are added).")
    ap.add_argument("--fixed", help='Args every run gets, as on a command line: "--hidden 64 --fake_cpg 1".')
    ap.add_argument("--vary", action="append", help="name=v1,v2,... (repeatable); every combination runs.")
    ap.add_argument("--train_script", default="train.py", help="Relative to this file.")
    ap.add_argument("--gpu", type=int, default=0, help="Physical GPU index (sets CUDA_VISIBLE_DEVICES).")
    ap.add_argument("--target", type=float, default=0.80, help="Fraction of GPU memory to fill.")
    ap.add_argument("--max_parallel", type=int, default=None,
                    help="Cap on concurrent runs (default 16 with a GPU monitor, 1 without).")
    ap.add_argument("--probe_seconds", type=float, default=90.0,
                    help="How long to sample a probe after its first epoch completes.")
    ap.add_argument("--probe_timeout", type=float, default=1800.0,
                    help="Give up waiting for a probe to become active after this long.")
    ap.add_argument("--mem_margin", type=float, default=1.25, help="Safety factor on the memory estimate.")
    ap.add_argument("--per_run_mem_mb", type=float, default=None, help="Skip probing: memory per run (MB).")
    ap.add_argument("--poll", type=float, default=5.0, help="Seconds between scheduler checks.")
    ap.add_argument("--stagger", type=float, default=15.0,
                    help="Seconds between launches, so each run's memory shows up before the next.")
    ap.add_argument("--progress", choices=("auto", "on", "off"), default="auto",
                    help="Live per-run status block: auto = only when stdout is a terminal.")
    ap.add_argument("--status_every", type=float, default=60.0,
                    help="Without a terminal, print the status block every N seconds.")
    ap.add_argument("--dry_run", action="store_true", help="Print the plan and launch nothing.")
    ap.add_argument("--no_results", action="store_true",
                    help="Do not build results/ when the sweep finishes.")
    ap.add_argument("--results_only", action="store_true",
                    help="Launch nothing: (re)build results/ for an existing sweep from its runs.")
    ap.add_argument("--results_seed", type=int, default=0,
                    help="Seed for the gait and joints drawn in results/reconstructions.png.")
    ap.add_argument("--results_cycles", type=float, default=3.0,
                    help="CPG cycles per run in results/reconstructions.png.")
    args = ap.parse_args()
    disp = Display(args.progress, args.status_every)

    train_py = Path(this_file_dir, args.train_script)
    if not train_py.exists() and not args.results_only:
        raise SystemExit(f"{train_py} not found")
    flags = train_flags(Path(this_file_dir, "submodules", "train_args.py"),
                        Path(this_file_dir, "submodules", "cpg.py"))
    name, fixed, vary = load_spec(args, flags)
    runs = plan_runs(vary)
    root = Path(this_file_dir, "outputs", "zsweeps", name)
    rel = lambda r: f"zsweeps/{name}/{r['name']}"
    cmd_of = lambda r: [sys.executable, str(train_py), *fixed,
                        *[t for k, v in r["params"].items() for t in tokens(k, v, flags[k])],
                        "--out_dir", rel(r)]
    sigs = list(dict.fromkeys(r["sig"] for r in runs))

    def results():
        """build_results on this sweep. Its fixed args come from sweep.json, so a bare
        --results_only still uses the sweep's own --gaits_dir. --gpu is applied before torch
        is first imported (it is not imported until here)."""
        if GPU(args.gpu).ok:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        disp.log(f"\nBuilding {root / 'results'} ...")
        try:
            build_results(root, json.loads((root / "sweep.json").read_text()).get("fixed", fixed),
                          args.results_seed, args.results_cycles)
            disp.log(f"  results done: {root / 'results'}")
        except Exception as e:
            disp.log(f"  results FAILED ({type(e).__name__}: {e}); the runs are intact. Rerun "
                     f"with: python sweep.py --name {name} --results_only")

    if args.results_only:
        if not (root / "sweep.json").exists():
            raise SystemExit(f"{root} holds no sweep.json; nothing to build results from.")
        results()
        return

    disp.log(f"Sweep '{name}': {len(runs)} run(s), {len(sigs)} resource signature(s) -> {root}")
    for k, v in vary.items():
        disp.log(f"  vary --{k}: {v}" + ("" if k in SAFE_ARGS else "   (resource-relevant: probed per value)"))
    if args.dry_run:
        for r in runs:
            disp.log(f"  {r['name']}\n      {shlex.join(cmd_of(r)[1:])}")
        return

    spec = {"fixed": fixed, "vary": vary, "train_script": args.train_script}
    root.mkdir(parents=True, exist_ok=True)
    mpath = root / "sweep.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text())
        if {k: manifest.get(k) for k in spec} != spec:
            raise SystemExit(f"{root} already holds a sweep with a different spec; use a new --name.")
        disp.log(f"  resuming ({sum(finished(root / r['name']) for r in runs)} already complete)")
    else:
        manifest = {**spec, "name": name, "created": now(), "estimates": {},
                    "runs": {r["name"]: {"index": r["index"], "params": r["params"], "sig": r["sig"],
                                         "cmd": shlex.join(cmd_of(r)[1:]), "status": "pending"}
                             for r in runs}}
    est = manifest.setdefault("estimates", {})
    pending = [r for r in runs if not finished(root / r["name"])]
    for r in runs:
        if r not in pending:
            manifest["runs"][r["name"]]["status"] = "complete"
    write_json(mpath, manifest)

    gpu = GPU(args.gpu)
    max_par = args.max_parallel or (16 if gpu.ok else 1)
    if not gpu.ok:
        disp.log(f"  no nvidia-smi: running up to {max_par} at a time without GPU monitoring")
    override = args.per_run_mem_mb is not None
    running, stopping = {}, {"n": 0}

    def on_signal(signum, frame):
        stopping["n"] += 1
        if stopping["n"] == 1:
            disp.log(f"\n[{now()}] stopping: no new launches; SIGINT sent to {len(running)} run(s) "
                  f"(signal again to kill them)")
            for p in running.values():
                try: os.killpg(p["proc"].pid, signal.SIGINT)
                except ProcessLookupError: pass
        else:
            for p in running.values():
                try: os.killpg(p["proc"].pid, signal.SIGKILL)
                except ProcessLookupError: pass
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    def launch(r):
        d = root / r["name"]; d.mkdir(parents=True, exist_ok=True)
        log = open(d / "train.log", "a"); log.write(f"\n===== {now()} {shlex.join(cmd_of(r)[1:])}\n"); log.flush()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if gpu.ok:
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        proc = subprocess.Popen(cmd_of(r), cwd=this_file_dir, stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        running[r["name"]] = {"proc": proc, "log": log, "run": r, "est": est.get(r["sig"]),
                              "t0": time.time(), "offset": 0, "tail": "", "stage": "starting",
                              "vis": None, "t_train": None, "ep_total": None, "msize": -1,
                              "mrows": 0, "probe": False}
        m = manifest["runs"][r["name"]]; m.update(status="running", start=now()); m.pop("end", None)
        write_json(mpath, manifest)
        disp.log(f"[{now()}] launched {r['name']}  ({len(running)} running)")

    def reap():
        for nm in [n for n, p in running.items() if p["proc"].poll() is not None]:
            p = running.pop(nm); p["log"].close(); rc = p["proc"].returncode
            cs = scrape(root / nm).get("config_status")
            status = ("complete" if rc == 0 and finished(root / nm) else
                      "stopped_early" if rc == 0 and cs == "complete" else
                      "interrupted" if stopping["n"] else "failed" if rc != 0 else "incomplete")
            manifest["runs"][nm].update(status=status, returncode=rc, end=now())
            write_json(mpath, manifest); write_summary(root, manifest)
            disp.log(f"[{now()}] {status:<11} {nm} (rc {rc}, {len(running)} running)")

    def probe(r):
        """Launch r with the GPU to itself and wait for its FIRST EPOCH to complete (a row in its
        metrics.csv): by then setup, calibration and the first-epoch compile are past, and training
        is at its steady load. Then sample for --probe_seconds. Estimate = peak memory above the
        pre-launch idle baseline, times --mem_margin."""
        base = [q for q in (gpu.query() for _ in range(3)) if q]
        idle_mem = max(q["mem"] for q in base)
        launch(r); nm = r["name"]; p = running[nm]; p["probe"] = True; proc = p["proc"]
        t0, started, samples = time.time(), None, []
        what = r["sig"] if r["sig"] != "[]" else "(no size-changing args)"
        disp.log(f"  probing {what} with {nm}: waiting for its first epoch, then sampling "
                 f"{args.probe_seconds:.0f}s")
        while time.time() - t0 < args.probe_timeout and proc.poll() is None and not stopping["n"]:
            if started is None:
                update_stage(p, root / nm / "train.log")
                long_epoch = p["t_train"] is not None and time.time() - p["t_train"] > 600
                if metrics_rows(p, root / nm / "metrics.csv") >= 1 or long_epoch:
                    started = time.time()                # (or 10 min into a very long first epoch)
                    disp.log(f"  {nm}: " + ("10 min into a long first epoch" if long_epoch and
                             not p["mrows"] else "first epoch done") +
                             f" after {hms(started - t0)}; sampling memory")
            else:
                q = gpu.query()
                if q:
                    samples.append((q["mem"] - idle_mem, q["util"]))
                if time.time() - started >= args.probe_seconds and len(samples) >= 3:
                    break
            idle(args.poll)
        if samples:
            mem = max(max(x[0] for x in samples), 1.0)
            us = sorted(x[1] for x in samples if x[1] is not None)
            e = {"mem_mb": mem * args.mem_margin,
                 "util": us[int(0.9 * (len(us) - 1))] if us else None}
        else:
            why = (f"exited (rc {proc.returncode}) before finishing an epoch; see its train.log"
                   if proc.poll() is not None else "finished no epoch within --probe_timeout")
            disp.log(f"  probe {why}: running this signature one at a time")
            e = {"mem_mb": float("inf"), "util": None}
        est[r["sig"]] = e; p.update(est=e, probe=False); write_json(mpath, manifest)
        q = gpu.query()
        k_mem = args.target * q["total"] / e["mem_mb"] if q else max_par
        k = int(min(k_mem, max_par))
        limit = "memory" if k_mem <= max_par else "--max_parallel"
        ut_txt = f" (busy {e['util']:.0f}% of the time alone)" if e.get("util") is not None else ""
        disp.log(f"  estimate: {e['mem_mb']:.0f} MB per run{ut_txt} -> about {k} at a time, "
                 f"limited by {limit}")

    gcache = {"t": 0.0, "q": None}

    def show():
        if not (disp.live or time.time() - disp.t_last >= disp.every):
            return                                   # nothing to draw yet; skip the file reads
        if gpu.ok and time.time() - gcache["t"] > 2.0:
            gcache.update(t=time.time(), q=gpu.query())
        nw = min(max((len(n) for n in running), default=10), 44)
        lines, frac_sum, rate_sum = [], 0.0, 0.0
        for nm, p in sorted(running.items(), key=lambda kv: kv[1]["run"]["index"]):
            d = root / nm
            update_stage(p, d / "train.log")
            st, pct, detail = p["stage"], 1.0, ""
            if st == "training":
                if p["ep_total"] is None:
                    p["ep_total"] = scrape(d).get("epochs_requested")
                k, n_ep = metrics_rows(p, d / "metrics.csv"), p["ep_total"]
                hist = p.setdefault("hist", []); t_now = time.time()
                hist.append((t_now, k)); hist[:] = [h for h in hist if t_now - h[0] <= 300]
                if len(hist) >= 2 and hist[-1][1] > hist[0][1]:   # epochs/min over the last 5 min
                    rate_sum += (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0]) * 60
                if n_ep:
                    k = min(k, n_ep); pct = 1 + 98 * k / n_ep; detail = f"ep {k}/{n_ep}"
                    if k and p["t_train"]:
                        detail += f"  eta {hms((time.time() - p['t_train']) / k * (n_ep - k))}"
                else:
                    detail = f"ep {k}"
            elif st in AFTER_TRAINING:
                pct = 99.0
                if st == "visualizing" and p["vis"]:
                    st = f"visualizing {p['vis']}/5"
            frac_sum += pct / 100
            tag = "  (probe)" if p["probe"] else ""
            lines.append(f"  {nm[:nw]:<{nw}}  {st:<16} {disp.bar(pct / 100)} {pct:5.1f}%  "
                         f"{hms(time.time() - p['t0']):>7}  {detail}{tag}")
        done = sum(r["status"] not in ("pending", "running", "not started")
                   for r in manifest["runs"].values())
        overall = (done + frac_sum) / max(len(runs), 1)
        head = (f"sweep {name}: {done}/{len(runs)} finished, {len(running)} running, "
                f"{len(pending)} queued  {disp.bar(overall, 24)} {overall * 100:5.1f}%")
        q = gcache["q"]
        if q:
            head += f"   GPU busy {q['util']:.0f}%" if q["util"] is not None else "   GPU"
            head += f"  {q['mem'] / 1024:.1f}/{q['total'] / 1024:.0f} GB"
        if rate_sum:
            head += f"   {rate_sum:.2f} ep/min total"
        disp.update([head] + lines)

    def idle(seconds):
        """Sleep, refreshing the status block about once a second."""
        end = time.time() + seconds
        while True:
            show()
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(1.0, left))

    def fits(e):
        if not running:
            return True                                  # never deadlock on an oversized run
        if len(running) >= max_par:
            return False
        if not gpu.ok:
            return True
        q = gpu.query()
        if q is None:
            return False
        ests = [p["est"] for p in running.values() if p["est"]]
        budget_mem = args.target * q["total"]
        return (sum(x["mem_mb"] for x in ests) + e["mem_mb"] <= budget_mem
                and q["mem"] + e["mem_mb"] <= budget_mem)          # estimates AND live free memory

    disp.log(f"  {len(pending)} to run, up to {max_par} at a time, target {args.target:.0%} of the GPU")
    while pending or running:
        reap()
        if pending and not stopping["n"]:
            r = pending[0]
            if override and r["sig"] not in est:
                est[r["sig"]] = {"mem_mb": args.per_run_mem_mb, "util": None}
            e = est.get(r["sig"])
            if gpu.ok and not (e and "mem_mb" in e):     # unknown estimate
                if not running:                          # a new signature probes alone
                    probe(pending.pop(0))
            elif fits(e or {"mem_mb": 0.0}):
                launch(pending.pop(0))
                idle(args.stagger)
                continue
        elif stopping["n"] and not running:
            break
        idle(args.poll)
    disp.close()

    for r in pending:
        manifest["runs"][r["name"]]["status"] = "not started"
    write_json(mpath, manifest); write_summary(root, manifest)
    done = [r for r in manifest["runs"].values() if r["status"] == "complete"]
    disp.log(f"\nDone: {len(done)}/{len(runs)} complete. Summary: {root / 'runs.csv'}")
    if args.no_results or stopping["n"]:
        disp.log(f"  results/ not built" + (" (stopped)" if stopping["n"] else "") +
                 f"; build it with: python sweep.py --name {name} --results_only")
    else:
        results()


if __name__ == "__main__":
    main()