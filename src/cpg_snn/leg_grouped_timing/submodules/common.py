"""
Shared utilities: the project folder, output routing (outputs/<phase>/<run>/<category>/...), run-config lookups (cfg_get), the grouped-arch test (is_grouped), JSON helpers, git info and joint names.
"""

import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np


# The project folder, one level above this package. The scripts live there, and outputs/ and the
# gait folder resolve from it exactly as they did when everything was one folder.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ═══════════════════════════════════════════════════════════════════
# Small utilities
# ═══════════════════════════════════════════════════════════════════

def json_safe(obj):
    """Recursively coerce numpy scalars/arrays, Paths and tuples to JSON types (a bare
    json.dump choking on a np.float32 would abort a run or lose its results).
    """
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None      # NaN/inf are not valid JSON
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def git_info():
    """Short commit hash + dirty flag of the repo this file lives in."""
    here = PROJECT_DIR
    def run(cmd):
        return subprocess.check_output(
            cmd, cwd=here, stderr=subprocess.DEVNULL, timeout=5
        ).decode().strip()
    try:
        commit = run(["git", "rev-parse", "--short", "HEAD"])
        dirty  = bool(run(["git", "status", "--porcelain"]))
        return {"commit": commit, "dirty": dirty}
    except Exception:                                    # noqa: BLE001
        return {"commit": None, "dirty": None}


# Output files are grouped into per-category subfolders of the run dir, routed by FILENAME so
# every call site passes a bare name and the layout lives here (train.py,
# visualize.py and reorganize_outputs.py all consult this table). Left LOOSE:
# metrics.csv, training_curves.png, transition.png, rmse_heatmap.png. model/ entries are
# exact names (plus the epoch<N>.pt pattern) so nothing unexpected is swept in,
# including .onnx.data (only written with --export_onnx 1).
OUT_ROUTES = (
    # (kind, pattern, subfolder);  kind is "prefix" | "exact" | "regex"
    ("prefix", "recon_",                      "recons"),
    ("prefix", "timing_alignment_",           "timing_alignments"),
    ("prefix", "membranes_",                  "membrane_waveforms"),
    ("prefix", "phase_fold_",                 "phase_folds"),
    ("exact",  "best_model.pt",               "model"),
    ("regex",  r"epoch\d+\.pt",               "model"),
    ("exact",  "cpg_lif_snn_config.json",     "model"),
    ("exact",  "cpg_lif_snn_step.onnx",       "model"),
    ("exact",  "cpg_lif_snn_step.onnx.data",  "model"),
    ("exact",  "alignment_summary.png",       "misc_info"),
    ("exact",  "burst_threshold.png",         "misc_info"),
    ("exact",  "cpg_raster.png",              "misc_info"),
    ("exact",  "routing_matrices.png",        "misc_info"),
    ("exact",  "tau_distributions.png",       "misc_info"),
    # visualize.py suffixes these with the checkpoint name for any non-best checkpoint,
    # so they never overwrite best_model's.
    ("prefix", "timing_summary",              "misc_info"),
    ("prefix", "alignment_scores",            "misc_info"),
)
OUT_CATEGORY_DIRS = tuple(dict.fromkeys(d for _, _, d in OUT_ROUTES))


def route_subdir(name):
    """Category subfolder for a filename, or "" to leave it loose."""
    for kind, pat, sub in OUT_ROUTES:
        if ((kind == "prefix" and name.startswith(pat))
                or (kind == "exact" and name == pat)
                or (kind == "regex" and re.fullmatch(pat, name))):
            return sub
    return ""


def out_path(out_dir, name):
    """Routed path for WRITING `name`, with its parent directory created."""
    p = Path(out_dir, route_subdir(name), name)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def in_path(in_dir, name):
    """Routed path for READING `name`, falling back to the loose location (older runs
    keep best_model.pt at the top level). If neither exists the routed path is
    returned, so errors point at where the file should now be.
    """
    routed = Path(in_dir, route_subdir(name), name)
    if routed.exists():
        return routed
    loose = Path(in_dir, name)
    return loose if loose.exists() else routed

# Anatomical name of the k-th joint in a leg, keyed by joints per leg.
JOINT_TYPE_NAMES = {2: ["shoulder", "knee"],
                    3: ["coxa", "femur", "tibia"]}


def joint_type_names(k):
    """Names for k joints-per-leg, falling back to generic labels."""
    return JOINT_TYPE_NAMES.get(k, [f"joint {i}" for i in range(k)])

def outputs_path(this_file_dir, rel=""):
    """this_file_dir/outputs[/rel], so a bare name like "test1" lands at outputs/test1.
    rel="" resolves to outputs itself.
    """
    return Path(this_file_dir, "outputs", rel) if rel else Path(this_file_dir, "outputs")


# Project phases: each run is filed under outputs/<phase>/<run>. Checked in order, first match
# wins; each rule gets (arch, drive_source, model) as recorded in a config (model is the config's
# top-level "model" string, which old configs without "arch" still have). To add a phase, append
# a row whose rule matches only the new runs. sort_outputs.py files existing runs by this table.
def _is_timing_grouped(arch, model):
    return arch == "timing_grouped" or model == "cpg_lif_timing_grouped"


RUN_PHASES = (
    ("1_leggrouped_permutation", lambda a, d, m: m == "cpg_lif_leggrouped_stateful"),
    ("2_dense",                  lambda a, d, m: a == "dense" or m == "cpg_lif_dense_stateful"),
    # drive_source did not exist before the cpg drives; the learned timing layer is what ran.
    ("3_timing_grouped_og",      lambda a, d, m: _is_timing_grouped(a, m) and d in (None, "timing")),
    ("4_cpg_drive",              lambda a, d, m: _is_timing_grouped(a, m) and d == "cpg"),
    ("5_cpg_lif_drive",          lambda a, d, m: _is_timing_grouped(a, m) and d == "cpg_lif"),
    ("6_neuromod_grouped",       lambda a, d, m: a == "neuromod_grouped"
                                                 or m == "cpg_lif_neuromod_grouped"),
)
PHASE_DIRS = tuple(name for name, _ in RUN_PHASES)


def run_phase(arch, drive_source, model=None):
    """The phase folder name for a run, or None if no rule matches."""
    for name, rule in RUN_PHASES:
        if rule(arch, drive_source, model):
            return name
    return None


def run_out_dir(this_file_dir, rel, arch, drive_source):
    """Where a new training run writes: outputs/<phase>/<rel>. Left as outputs/<rel> when rel is
    '' (outputs/ itself), absolute, already starts with a phase folder or zsweeps/ (sweep.py
    places its own runs), or no phase rule matches.
    """
    if not rel or Path(rel).is_absolute():
        return outputs_path(this_file_dir, rel)
    first = Path(rel).parts[0]
    phase = run_phase(arch, drive_source)
    if first in PHASE_DIRS or first == "zsweeps" or phase is None:
        return outputs_path(this_file_dir, rel)
    return outputs_path(this_file_dir, str(Path(phase, rel)))


def find_run_dir(this_file_dir, rel):
    """Where an existing run is: outputs/<rel> if it exists (unsorted runs, explicit phase paths,
    sweeps), else the one phase folder holding <rel>. Several matches is an error; none returns
    outputs/<rel> so the caller's not-found message names the plain path.
    """
    plain = outputs_path(this_file_dir, rel)
    if not rel or plain.exists() or Path(rel).is_absolute():
        return plain
    hits = [p for p in (outputs_path(this_file_dir, str(Path(ph, rel))) for ph in PHASE_DIRS)
            if p.exists()]
    if len(hits) > 1:
        raise SystemExit(f"'{rel}' exists in several phase folders: "
                         + ", ".join(str(h) for h in hits) + ". Pass the phase folder too.")
    return hits[0] if hits else plain


# ═══════════════════════════════════════════════════════════════════
# Config lookups (used by visualize.py, inference.py)
# ═══════════════════════════════════════════════════════════════════

def cfg_get(cfg, key, default=None):
    """Look a key up at the config top level, then `model_detail`, then the verbatim `args`
    dump (the config records facts more than once on purpose: deployment contract,
    reproduction record, what was typed). Older configs lack newer keys, hence the default.
    """
    for src in (cfg, cfg.get("model_detail", {}), cfg.get("args", {})):
        if isinstance(src, dict) and src.get(key) is not None:
            return src[key]
    return default


# Architectures built from disconnected per-group sub-networks (everything except dense).
# Code that used to test `arch == "timing_grouped"` tests this, so the current
# neuromod_grouped and the legacy timing_grouped take the same grouped-model paths.
GROUPED_ARCHS = ("neuromod_grouped", "timing_grouped")


def is_grouped(arch):
    return arch in GROUPED_ARCHS