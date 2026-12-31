"""
NPJ paper figures, drawn at their final printed size.

Each function writes one sub-panel as an editable vector file (SVG with live text, plus a
PDF with embedded TrueType text) for assembly in Illustrator. Panel letters, bold panel
titles, schematics and overlay boxes are added there, so nothing here draws them; only the
regular-weight axis titles and labels come from matplotlib.

Everything is sized in millimetres on a fixed grid: an axes box is placed with
fig.add_axes at an exact mm position, and the figure is saved without a tight bounding
box, so the file is exactly FIG_W x FIG_H mm and its 7 pt text stays 7 pt when placed at
100% in Illustrator.

Style: plt.style.use(["BLIF", "no-latex"]) (Vishnu's paper style) inside npj_style(). If
that style is not installed, a fallback approximating it (read off his Figure 5 SVG) is
used instead, with a printed warning. Either way the settings the layouts and the
Illustrator workflow depend on are applied last: Arial 7 pt everywhere, live text, the
tick and label pads the mm layouts assume, and a fixed (not tight) bounding box.

Inputs are numpy arrays only: the model is run in viz_pipeline (_npj_figure_3), so this
module never touches torch itself (drive_channels is imported lazily from analysis).
"""

import contextlib
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .common import joint_type_names

MM = 1 / 25.4                       # inches per mm

# ═══════════════════════════════════════════════════════════════════
# Shared palette and type
# ═══════════════════════════════════════════════════════════════════

# CPG neuron colors, neuron 1 first: exactly the six Vishnu uses for the CPG rasters in
# Figure 5 (Okabe-Ito blue, orange, bluish green, a darkened yellow, reddish purple, and
# Tol's indigo), so a neuron has one color across the paper. Every spike that comes from
# CPG neuron i (raster, timing carpets, timing-grouping lanes) is drawn in color i.
NPJ_CPG_COLORS = ["#0072b2", "#e69f00", "#009e73", "#c7b400", "#cc79a7", "#332288"]
# Joint traces in grays, so that color means only "which CPG neuron" in these figures:
# the CPG palette already holds blue, orange and green, so the usual blue/orange/green
# joint colors would make a blue carpet tick ambiguous between neuron 1 and the coxa.
# The grays are Vishnu's (#6a6a6a, #b0b0b0 in Figure 5).
NPJ_JOINT_COLORS = ["#000000", "#6a6a6a", "#b0b0b0"]

# One color per leg (Figure 3b), Leg 1 first: the CPG palette, so 3a and 3b share one
# palette. Leg i takes CPG neuron i's color, which means a color names a neuron in 3a
# and a leg in 3b. Reuse these for the legs in the Illustrator hexapods.
NPJ_LEG_COLORS = list(NPJ_CPG_COLORS)

NPJ_FONT = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
NPJ_FONT_SIZE = 7                   # titles, axis labels, legends (bold titles, as in Fig. 5)
NPJ_TICK_SIZE = 6                   # tick labels, and the "Leg N" row labels of 3a
NPJ_TRACE_LW = 0.8                  # joint traces, pt
NPJ_SPIKE_LW = 0.5                  # spike ticks, pt
NPJ_SPIKE_H = 0.8                   # spike tick height, fraction of a raster lane

# ═══════════════════════════════════════════════════════════════════
# Figure 3 content (CLI: --pub_align_gaits, --pub_group_gaits)
# ═══════════════════════════════════════════════════════════════════

NPJ_WARM_CYCLES = 2.0               # free-run before a window, cycles
NPJ_FIG3A_CYCLES = 2.0              # window of panel 3a (same as 3b)
NPJ_FIG3A_LEGS = (0, 1, 2)          # legs shown in 3a, 0-based (printed as Leg 1..3)
# For left/right (turning) gaits: the middle legs' coxa motion is meaningless there, so
# show legs 1, 3, 4 (front-left, rear-left, front-right) instead.
NPJ_FIG3A_LEGS_TURN = (0, 2, 3)
NPJ_FIG3B_CYCLES = 2.0              # window of panel 3b
NPJ_FIG3A_TITLES = ("CPG burst sequence", "Spikes concentrated at peak motion")


def npj_fig3a_legs(gait_name):
    """Legs for panel 3a: NPJ_FIG3A_LEGS_TURN for a gait whose name has a _left or _right
    part (tripod_left, ripple_right, ...), NPJ_FIG3A_LEGS otherwise."""
    parts = str(gait_name).lower().split("_")
    return NPJ_FIG3A_LEGS_TURN if ("left" in parts or "right" in parts) else NPJ_FIG3A_LEGS


def cpg_colors(n):
    """n CPG neuron colors. Only n <= 6 is colorblind-safe; beyond that the palette is
    extended from cividis (with a warning) so a larger CPG still renders."""
    if n <= len(NPJ_CPG_COLORS):
        return NPJ_CPG_COLORS[:n]
    print(f"    WARNING: {n} CPG neurons but only {len(NPJ_CPG_COLORS)} colorblind-safe "
          f"colors; using cividis, whose neighbors are hard to tell apart.")
    cm = plt.get_cmap("cividis")
    return [mpl.colors.to_hex(cm(i / (n - 1))) for i in range(n)]


# Used only when the BLIF style is missing; values read off Vishnu's Figure 5 SVG (0.5 pt
# axes and 2 pt outward ticks, 0.4-0.5 pt lines, white background).
_FALLBACK_RC = {
    "axes.linewidth":       0.5,
    "axes.grid":            False,
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "xtick.major.width":    0.5,
    "ytick.major.width":    0.5,
    "xtick.minor.visible":  False,
    "ytick.minor.visible":  False,
    "lines.linewidth":      NPJ_TRACE_LW,
    "legend.frameon":       False,
    "figure.facecolor":     "white",
    "savefig.facecolor":    "white",
}

# Applied after the style either way: the mm layouts below assume these pads and sizes,
# and the Illustrator workflow needs live text and an exactly sized page.
_ENFORCED_RC = {
    "font.family":          NPJ_FONT,
    "font.size":            NPJ_FONT_SIZE,
    "axes.titlesize":       NPJ_FONT_SIZE,
    "axes.titleweight":     "bold",
    "axes.titlepad":        2.0,
    "axes.labelsize":       NPJ_FONT_SIZE,
    "axes.labelweight":     "normal",
    "axes.labelpad":        2.0,
    "xtick.labelsize":      NPJ_TICK_SIZE,
    "ytick.labelsize":      NPJ_TICK_SIZE,
    "xtick.major.size":     2.0,
    "ytick.major.size":     2.0,
    "xtick.major.pad":      1.5,
    "ytick.major.pad":      1.5,
    "legend.fontsize":      NPJ_FONT_SIZE,
    "legend.title_fontsize": NPJ_FONT_SIZE,
    "figure.titlesize":     NPJ_FONT_SIZE,
    "axes.unicode_minus":   True,       # U+2212, as in Figure 5
    "text.usetex":          False,
    "pdf.fonttype":         42,         # TrueType: text stays text in Illustrator
    "ps.fonttype":          42,
    "svg.fonttype":         "none",     # SVG <text> elements, not glyph paths
    "savefig.bbox":         "standard", # not tight: the file is exactly the figure size
    "savefig.pad_inches":   0.0,
}


@contextlib.contextmanager
def npj_style():
    """The paper style for the duration of the block; rcParams are restored on exit, so
    the diagnostic figures and the older publication figures are unaffected."""
    with mpl.rc_context():
        mpl.rcParams.update(_FALLBACK_RC)
        try:
            import scienceplots  # noqa: F401  (registers "no-latex" in SciencePlots >= 2)
        except ImportError:
            pass
        try:
            plt.style.use(["BLIF", "no-latex"])
        except (OSError, ValueError):
            # One at a time, so a missing no-latex does not take BLIF with it.
            missing = []
            for st in ("BLIF", "no-latex"):
                try:
                    plt.style.use(st)
                except (OSError, ValueError):
                    missing.append(st)
            if "BLIF" in missing:
                print(f"    WARNING: matplotlib style BLIF not found; using the built-in "
                      f"approximation of it. Put BLIF.mplstyle in "
                      f"{mpl.get_configdir()}/stylelib/ to use the real one.")
            if "no-latex" in missing:
                print("    (style no-latex not found: pip install SciencePlots. Harmless "
                      "here, text.usetex is forced off anyway.)")
        mpl.rcParams.update(_ENFORCED_RC)
        yield


def _new_fig(w_mm, h_mm):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def _axes_mm(fig, w_mm, h_mm, x, y, w, h):
    """An axes box at (x, y) mm from the figure's bottom-left, w x h mm, with the
    mockup's open look (left and bottom spines only)."""
    ax = fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _save_npj(fig, out_dir, name):
    """SVG and PDF for Illustrator, PNG only to eyeball. Into <out_dir>/publication/npj/."""
    d = Path(out_dir, "publication", "npj")
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        p = d / f"{name}.{ext}"
        fig.savefig(p, dpi=600 if ext == "png" else None)
        print(f"    [saved] {p}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════

def cycle_axis(phase, phase_zero=0.0):
    """Time in CPG cycles for a window that starts on a gait-table restart: completed
    cycles plus the table phase, so the axis reads exactly 0, 1, 2 at every restart even
    though real-CPG cycles are not all the same number of steps."""
    p = np.asarray(phase, dtype=np.float64)
    if np.isnan(p).any():
        raise SystemExit("NPJ figure: the CPG phase is undefined inside the plotted window "
                         "(it is only defined between neuron-1 burst onsets). Raise --n_steps.")
    rp = (p + phase_zero) % 1.0
    wraps = np.r_[0, np.cumsum(rp[1:] < rp[:-1])]
    return wraps + rp


def _sub_of_leg(group_cols, leg_cols):
    """leg -> sub-networks driving it, ordered by their first joint (coxa first)."""
    leg_of = {c: l for l, cols in enumerate(leg_cols) for c in cols}
    k_of = {c: k for cols in leg_cols for k, c in enumerate(cols)}
    out = {l: [] for l in range(len(leg_cols))}
    for g, cols in enumerate(group_cols):
        legs = {leg_of.get(c) for c in cols}
        if len(legs) != 1 or None in legs:
            raise SystemExit(f"NPJ figure: sub-network {g} drives columns {list(cols)}, "
                             f"which are not all in one leg; the per-leg figures need "
                             f"per_leg or per_joint decoders.")
        out[legs.pop()].append(g)
    for l in out:
        out[l].sort(key=lambda g: k_of[group_cols[g][0]])
    return out


def _channel_trains(drive, subs):
    """(trains (n, C) bool, channels, alphas) for the union of sub-networks `subs`.

    A channel's train is the OR over the sub-networks of unit (g, channel), so it marks
    every step at which that CPG neuron reached one of them through the timing layer.
    Channels are kept and shaded by the rule every timing figure uses (drive_channels,
    frac=None: every channel that fires, alpha relative to the busiest), counted over the
    plotted window.
    """
    from .analysis import drive_channels      # lazy: analysis imports torch
    d = np.asarray(drive)[:, list(subs), :] > 0          # (n, k, C)
    trains = d.any(axis=1)                               # (n, C)
    idx, alpha = drive_channels(d.sum(axis=(0, 1)).astype(np.float64), frac=None)
    return trains, [int(i) for i in idx], [float(a) for a in alpha]


def _draw_lane(ax, x, trains, chans, alphas, colors, y0, h):
    """One raster lane centred on y0, h data units tall, a tick per spike in its CPG
    neuron's color."""
    for ch, a in zip(chans, alphas):
        idx = np.flatnonzero(trains[:, ch])
        if idx.size:
            ax.vlines(x[idx], y0 - h / 2, y0 + h / 2, colors=colors[ch], alpha=a,
                      lw=NPJ_SPIKE_LW, capstyle="butt")


# ═══════════════════════════════════════════════════════════════════
# Figure 3a: CPG bursts above per-leg joint traces with timing carpets
# ═══════════════════════════════════════════════════════════════════

# Layout, mm. Panel 3a and 3b share FIG3_H and the top/bottom of their axes stacks so they
# line up side by side in Illustrator.
FIG3_H = 77.0
_F3_TOP = 3.6                       # above the first axes: its title
_F3_BOT = 7.0                       # below the last axes: tick labels + x label
FIG3A_W, _A_L, _A_R = 66.0, 10.5, 1.5
_A_CPG_H = 13.0                     # CPG raster axes
_A_CPG_XLAB = 6.6                   # under the CPG raster: tick labels + x label
_A_TITLE2 = 3.4                     # second title
_A_LABEL = 2.8                      # above each leg axes: "Leg N" (and, on the first, the legend)
_A_CARPET_ROW = 0.9                 # mm per carpet row (one per sub-network of the leg)
_A_CARPET_ROW_MAX = 1.4             # a single row (per_leg) may be this tall
_A_CARPET_GAP = 0.4                 # traces' -100 to the carpet, mm
_A_TRACE_MIN = 6.5                  # least height for the trace area, mm
_A_TRACE_PAD = 0.04                 # trace area margin above/below the data, of its span


def fig_npj_timing_alignment(cpg, x, pred, drive, table, leg_cols, group_cols, out_dir,
                             name, legs=NPJ_FIG3A_LEGS, titles=NPJ_FIG3A_TITLES):
    """
    Panel 3a. Top: the CPG raster, neuron 1 on top. Below: one axes per leg in `legs`,
    the network's coxa/femur/tibia output each scaled to its own target range (-100 to
    100%, the gait table's min to max over the cycle; the output may overshoot it, so the
    y limits follow the data, shared by every leg), with that leg's timing-layer
    spikes as a carpet underneath, each tick in the color of the CPG neuron it came from.

    The carpet has one row per sub-network driving the leg: one under per_leg decoders,
    three (coxa, femur, tibia, top to bottom) under per_joint. "Leg N" sits in a thin row
    above each axes, and the joint legend on the right of the first such row, so neither
    covers a trace.

    cpg (n, C), drive (n, G, C) binary; x (n,) cycles from cycle_axis; pred (n, J) degrees;
    table (R, J) the gait table in degrees.
    """
    n_cpg = cpg.shape[1]
    colors = cpg_colors(n_cpg)
    subs = _sub_of_leg(group_cols, leg_cols)
    n_rows = max(len(subs[l]) for l in legs)
    jn = joint_type_names(max(len(c) for c in leg_cols))
    n_cyc = float(np.ceil(x[-1] - 1e-9)) if len(x) else 1.0

    W, H = FIG3A_W, FIG3_H
    aw = W - _A_L - _A_R
    n_leg = len(legs)
    cpg_y = H - _F3_TOP - _A_CPG_H
    leg_top = cpg_y - _A_CPG_XLAB - _A_TITLE2             # top of the first label row
    leg_h = (leg_top - _F3_BOT) / n_leg - _A_LABEL
    row_mm = _A_CARPET_ROW_MAX if n_rows == 1 else _A_CARPET_ROW
    trace_mm = leg_h - _A_CARPET_GAP - n_rows * row_mm
    if trace_mm < _A_TRACE_MIN:
        raise SystemExit(f"fig_npj_timing_alignment: {n_leg} legs leave {trace_mm:.1f} mm "
                         f"for each leg's traces; show fewer legs or raise FIG3_H.")
    fig = _new_fig(W, H)

    # ── CPG raster ──
    ax = _axes_mm(fig, W, H, _A_L, cpg_y, aw, _A_CPG_H)
    for i in range(n_cpg):
        idx = np.flatnonzero(cpg[:, i] > 0)
        ax.vlines(x[idx], i - NPJ_SPIKE_H / 2, i + NPJ_SPIKE_H / 2, colors=colors[i],
                  lw=NPJ_SPIKE_LW, capstyle="butt")
    ax.set_ylim(n_cpg - 0.5, -0.5)                       # neuron 1 on top
    ax.set_yticks(range(n_cpg))
    ax.set_yticklabels([f"N{i + 1}" for i in range(n_cpg)])
    ax.set_xlim(0, n_cyc)
    ax.set_xticks(np.arange(0, n_cyc + 1e-9, 0.5 if n_cyc <= 1 else 1.0))
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.set_xlabel("Time (CPG cycles)")
    ax.set_title(titles[0])

    # ── leg axes ──
    # Data units: the scaled traces (at least -100..100, wider if the output overshoots);
    # the carpet sits below, sized in mm so its rows keep their height whatever the leg
    # axes height.
    scaled = {}
    for l in legs:
        for c in leg_cols[l]:
            lo, hi = float(table[:, c].min()), float(table[:, c].max())
            scaled[c] = 200.0 * (pred[:, c] - lo) / max(hi - lo, 1e-6) - 100.0
    d_lo = min(-100.0, min(float(np.nanmin(v)) for v in scaled.values()))
    d_hi = max(100.0, max(float(np.nanmax(v)) for v in scaled.values()))
    pad = _A_TRACE_PAD * (d_hi - d_lo)
    top_u, trace_lo = d_hi + pad, d_lo - pad
    k = (top_u - trace_lo) / trace_mm                    # data units per mm
    row_u = row_mm * k
    carpet_top = trace_lo - _A_CARPET_GAP * k
    bottom_u = carpet_top - n_rows * row_u
    leg_axes = []
    for r, l in enumerate(legs):
        y = leg_top - (r + 1) * (leg_h + _A_LABEL)
        ax = _axes_mm(fig, W, H, _A_L, y, aw, leg_h)
        fig.text(_A_L / W, (y + leg_h + 0.35) / H, f"Leg {l + 1}", ha="left",
                 va="bottom", fontsize=NPJ_TICK_SIZE)
        leg_axes.append(ax)
        for kk, c in enumerate(leg_cols[l]):
            ax.plot(x, scaled[c], color=NPJ_JOINT_COLORS[kk % len(NPJ_JOINT_COLORS)],
                    lw=NPJ_TRACE_LW, solid_capstyle="butt",
                    label=jn[kk][:1].upper() + jn[kk][1:])
        for q, g in enumerate(subs[l]):
            tr, ch, al = _channel_trains(drive, [g])
            _draw_lane(ax, x, tr, ch, al, colors, carpet_top - (q + 0.5) * row_u,
                       NPJ_SPIKE_H * row_u)
        ax.set_ylim(bottom_u, top_u)
        ax.set_yticks([-100, 0, 100])
        ax.set_xlim(0, n_cyc)
        ax.set_xticks(np.arange(0, n_cyc + 1e-9, 0.5 if n_cyc <= 1 else 1.0))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        if r < n_leg - 1:
            ax.tick_params(labelbottom=False)
    leg_axes[-1].set_xlabel("Time (CPG cycles)")

    # Second title and the shared y label, placed in mm so they do not depend on the
    # leg axes' tick label widths.
    t2_y = leg_top + _A_TITLE2 * 0.45
    fig.text((_A_L + aw / 2) / W, t2_y / H, titles[1], ha="center", va="center",
             fontsize=NPJ_FONT_SIZE, fontweight="bold")
    fig.text(1.2 / W, ((leg_top + _F3_BOT) / 2) / H, "Joint angle (%)", rotation=90,
             ha="left", va="center")
    h, lb = leg_axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower right", ncol=len(h), frameon=False,
               bbox_to_anchor=((_A_L + aw) / W, (leg_top - _A_LABEL + 0.15) / H),
               handlelength=1.0, columnspacing=0.6, handletextpad=0.3,
               borderpad=0.0, borderaxespad=0.0)
    _save_npj(fig, out_dir, name)


# ═══════════════════════════════════════════════════════════════════
# Figure 3b: timing spikes per leg, one axes per gait
# ═══════════════════════════════════════════════════════════════════

FIG3B_W, _B_L, _B_R = 45.0, 7.5, 2.0
_B_BETWEEN = 7.0                    # between gait axes: tick labels + next title


def fig_npj_timing_grouping(panels, n_cpg, leg_cols, group_cols, out_dir, name):
    """
    Panel 3b. One axes per gait, stacked: a lane per leg (Leg 1 on top) holding every
    timing-layer spike that reaches any of that leg's sub-networks, in that leg's color
    (NPJ_LEG_COLORS), so legs that move together show as lanes with matching burst
    times. Alpha still follows each CPG channel's spike share, as in every timing figure.

    panels: [(title, x (n,) cycles, drive (n, G, C) binary), ...], top to bottom.
    """
    subs = _sub_of_leg(group_cols, leg_cols)
    n_leg = len(leg_cols)
    if n_leg > len(NPJ_LEG_COLORS):
        raise SystemExit(f"fig_npj_timing_grouping: {n_leg} legs but only "
                         f"{len(NPJ_LEG_COLORS)} NPJ_LEG_COLORS.")
    W, H = FIG3B_W, FIG3_H
    aw = W - _B_L - _B_R
    m = len(panels)
    ah = (H - _F3_TOP - _F3_BOT - _B_BETWEEN * (m - 1)) / m
    if ah < 8.0:
        raise SystemExit(f"fig_npj_timing_grouping: {m} gaits leave {ah:.1f} mm per axes; "
                         f"use fewer gaits or raise FIG3_H.")
    fig = _new_fig(W, H)
    for p, (title, x, drive) in enumerate(panels):
        y = H - _F3_TOP - (p + 1) * ah - p * _B_BETWEEN
        ax = _axes_mm(fig, W, H, _B_L, y, aw, ah)
        n_cyc = float(np.ceil(x[-1] - 1e-9)) if len(x) else 1.0
        for l in range(n_leg):
            tr, ch, al = _channel_trains(drive, subs[l])
            _draw_lane(ax, x, tr, ch, al, [NPJ_LEG_COLORS[l]] * n_cpg, l, NPJ_SPIKE_H)
        ax.set_ylim(n_leg - 0.5, -0.5)                   # Leg 1 on top
        ax.set_yticks(range(n_leg))
        ax.set_yticklabels([f"Leg {l + 1}" for l in range(n_leg)])
        ax.set_xlim(0, n_cyc)
        ax.set_xticks(np.arange(0, n_cyc + 1e-9, 1.0))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        ax.set_title(title)
        if p == m - 1:
            ax.set_xlabel("Time (CPG cycles)")
    _save_npj(fig, out_dir, name)


# ═══════════════════════════════════════════════════════════════════
# Figure 4 content (CLI: --pub_recon_gaits, --pub_transition_seq, --pub_mix_gaits,
# --pub_mix_alpha)
# ═══════════════════════════════════════════════════════════════════

# Joint colors for Figure 4, coxa/femur/tibia: Okabe-Ito blue, orange, bluish green. Figure
# 4 draws no CPG spikes, so these cannot be mistaken for CPG neurons there.
NPJ_JOINT_COLORS_FIG4 = ["#0072b2", "#e69f00", "#009e73"]
NPJ_TARGET_LW = 0.7                 # target traces (dashed)
NPJ_TARGET_DASH = (0, (2.4, 1.3))
# Blend weight alpha (Figure 4c and its RMSE plot): reddish purple to indigo, monotone in
# lightness and clear of the joint colors.
NPJ_ALPHA_CMAP = mpl.colors.LinearSegmentedColormap.from_list("npj_alpha",
                                                              ["#cc79a7", "#332288"])
NPJ_FIG4_LEG = 0                    # leg shown in Figure 4, 0-based (printed as Leg 1)
NPJ_FIG4_CYCLES = 3.0               # window of 4a and 4c
NPJ_FIG4_CENTER = True              # 4a / 4c: each joint minus its target's mean, so the
                                    # three joints share one axis without their offsets
NPJ_RMSE_CYCLES = 10.0              # evaluation window of every RMSE (starts with the 4a window)
NPJ_FIG4B_SEG_CYCLES = (1.0, 2.0)   # 4b segment lengths, uniform in this range (cycles)
NPJ_SETTLE_SWITCHES = 30            # switches in the settling-time measurement
NPJ_SETTLE_TOL = 0.10               # tolerance band: steady level + this x the switch size
NPJ_SETTLE_HOLD_CYCLES = 0.5        # settled once inside the band for this long
NPJ_MIX_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # the RMSE-vs-alpha plot's grid


def _cap(s):
    return s[:1].upper() + s[1:]


# Gaits with no direction: plotting.gait_label would call "stand" "Stand forwards".
NPJ_NO_DIRECTION = ("stand",)


def npj_gait_label(name):
    """plotting.gait_label ('tripod' -> 'Tripod forwards'), except for NPJ_NO_DIRECTION."""
    if name in NPJ_NO_DIRECTION:
        return _cap(name.replace("_", " "))
    from .plotting import gait_label          # lazy: plotting imports torch
    return gait_label(name)


def _center(pred, tgt):
    """Both minus the target's per-joint mean (NPJ_FIG4_CENTER), else unchanged."""
    if not NPJ_FIG4_CENTER:
        return pred, tgt
    m = tgt.mean(axis=0, keepdims=True)
    return pred - m, tgt - m


def _ylabel_fig4():
    return "Joint angle \u2212 mean (\u00b0)" if NPJ_FIG4_CENTER else "Joint angle (\u00b0)"


def _shared_ylim(arrays, pad=0.06):
    lo = min(float(np.nanmin(a)) for a in arrays)
    hi = max(float(np.nanmax(a)) for a in arrays)
    p = pad * max(hi - lo, 1e-6)
    return lo - p, hi + p


def _joint_traces(ax, x, pred, tgt):
    """Target dashed, output solid, one color per joint."""
    for k in range(pred.shape[1]):
        c = NPJ_JOINT_COLORS_FIG4[k % len(NPJ_JOINT_COLORS_FIG4)]
        ax.plot(x, tgt[:, k], color=c, lw=NPJ_TARGET_LW, ls=NPJ_TARGET_DASH,
                dash_capstyle="butt")
        ax.plot(x, pred[:, k], color=c, lw=NPJ_TRACE_LW, solid_capstyle="butt")


def _cycle_ticks(ax, n_cyc, step=1.0):
    """x from 0 to n_cyc cycles, ticks every `step` cycles up to the axis end (none past it)."""
    ax.set_xlim(0, n_cyc)
    ax.set_xticks(np.arange(0, n_cyc + 1e-9, step))
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))


def _joint_legend_handles(jnames):
    style = [Line2D([], [], color="0.35", lw=NPJ_TARGET_LW, ls=NPJ_TARGET_DASH),
             Line2D([], [], color="0.35", lw=NPJ_TRACE_LW)]
    joints = [Line2D([], [], color=NPJ_JOINT_COLORS_FIG4[k % 3], lw=NPJ_TRACE_LW)
              for k in range(len(jnames))]
    return style, ["Target", "SNN output"], joints, [_cap(j) for j in jnames]


# Layout, mm. 4a, 4b and 4c share FIG4_H so they line up side by side.
FIG4_H = 72.0
_F4_TOP = 0.6                       # above the first title row
_F4_BOT = 7.0                       # tick labels + x label
_F4_TITLE = 3.2                     # an axes title row


def fig_npj_reconstruction(panels, jnames, out_dir, name):
    """
    Panel 4a. One axes per gait, stacked: one leg's joints, target dashed and SNN output
    solid, a color per joint. The y axis is shared, so the gaits compare directly.

    panels: [(title, x (n,) cycles, pred (n, k) deg, target (n, k) deg), ...].
    """
    W, H, L, AW = 60.0, FIG4_H, 9.5, 30.0
    m = len(panels)
    ah = (H - _F4_TOP - _F4_BOT) / m - _F4_TITLE
    fig = _new_fig(W, H)
    data = [_center(p, t) for _, _, p, t in panels]
    ylim = _shared_ylim([a for pt in data for a in pt])
    axes = []
    for i, ((title, x, _, _), (p, t)) in enumerate(zip(panels, data)):
        y = H - _F4_TOP - (i + 1) * (_F4_TITLE + ah)
        ax = _axes_mm(fig, W, H, L, y, AW, ah)
        axes.append(ax)
        _joint_traces(ax, x, p, t)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
        _cycle_ticks(ax, float(np.ceil(x[-1] - 1e-9)))
        ax.set_title(title)
        if i < m - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (CPG cycles)")
    fig.text(1.0 / W, ((H - _F4_TOP + _F4_BOT) / 2) / H, _ylabel_fig4(), rotation=90,
             ha="left", va="center")
    sh, sl, jh, jl = _joint_legend_handles(jnames)
    kw = dict(frameon=False, handlelength=1.6, handletextpad=0.4, labelspacing=0.3,
              borderpad=0.0, borderaxespad=0.0, loc="upper left")
    x_leg = (L + AW + 1.5) / W
    top0 = axes[0].get_position().y1
    fig.legend(sh, sl, bbox_to_anchor=(x_leg, top0), **kw)
    fig.legend(jh, jl, bbox_to_anchor=(x_leg, axes[-1].get_position().y1), **kw)
    _save_npj(fig, out_dir, name)


def fig_npj_rmse_bars(rows, out_dir, name):
    """
    Side plot for 4a: one bar per gait, RMSE over all joints, value written at the bar end.
    rows: [(label, rmse_deg, highlighted), ...] top to bottom; highlighted bars (the gaits
    drawn in 4a) are dark gray, the rest light gray.
    """
    n = len(rows)
    L, AW, R, T, B, BAR = 19.5, 15.0, 1.0, 3.6, 7.0, 3.0
    W, H = L + AW + R, T + B + BAR * n
    fig = _new_fig(W, H)
    ax = _axes_mm(fig, W, H, L, B, AW, BAR * n)
    vals = np.array([r[1] for r in rows], dtype=float)
    ax.barh(np.arange(n), vals, height=0.62, color=["0.35" if r[2] else "0.72" for r in rows],
            edgecolor="none")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.1f}\u00b0", va="center", ha="left", fontsize=NPJ_TICK_SIZE)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, float(np.nanmax(vals)) * 1.45 if n else 1)   # room for the values
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    ax.set_xlabel("RMSE (\u00b0)")
    ax.set_title("Joint-angle RMSE")
    ax.title.set_x((W / 2 - L) / AW)                    # centered on the page, not the bars
    _save_npj(fig, out_dir, name)


def _label_tiers(centers_mm, widths_mm, gap=0.8):
    """Tier (0 or 1) per label so no two on a tier overlap: a label goes up a tier only
    when it would touch its neighbor on tier 0."""
    tiers, right = [], {0: -1e9, 1: -1e9}
    for c, w in zip(centers_mm, widths_mm):
        t = 0 if c - w / 2 >= right[0] + gap else 1
        tiers.append(t)
        right[t] = c + w / 2
    return tiers


def fig_npj_transitions(x, pred, tgt, starts_x, labels, jnames, out_dir, name):
    """
    Panel 4b. One continuous free run through a gait sequence, never resetting state, with
    switches at arbitrary phases: one axes per joint of one leg, target (the active gait's)
    dashed and SNN output solid, dashed vertical lines at the switches, each segment's gait
    named above it.

    x (n,) cycles; pred, tgt (n, k) deg; starts_x: segment starts in cycles (first is 0);
    labels: one gait label per segment.
    """
    W, H, L, AW = 70.0, FIG4_H, 10.5, 58.0
    GAP = 1.2                                            # between joint axes
    n_cyc = float(x[-1]) if len(x) else 1.0
    ends = list(starts_x[1:]) + [n_cyc]
    centers = [(a + b) / 2 for a, b in zip(starts_x, ends)]
    lab2 = [lb.replace(" ", "\n", 1) for lb in labels]
    # width estimate for 6 pt Arial (0.55 em per character), only to pick tiers
    widths = [max(len(s) for s in t.split("\n")) * 0.55 * NPJ_TICK_SIZE * 25.4 / 72
              for t in lab2]
    tiers = _label_tiers([c / n_cyc * AW for c in centers], widths)
    line_mm = NPJ_TICK_SIZE * 1.2 * 25.4 / 72
    tier_h = 2 * line_mm + 0.4
    top_block = tier_h * (1 + max(tiers, default=0)) + 0.8
    k = pred.shape[1]
    ah = (H - _F4_TOP - top_block - _F4_BOT - GAP * (k - 1)) / k
    fig = _new_fig(W, H)
    axes = []
    for j in range(k):
        y = H - _F4_TOP - top_block - (j + 1) * ah - j * GAP
        ax = _axes_mm(fig, W, H, L, y, AW, ah)
        axes.append(ax)
        c = NPJ_JOINT_COLORS_FIG4[j % len(NPJ_JOINT_COLORS_FIG4)]
        ax.plot(x, tgt[:, j], color=c, lw=NPJ_TARGET_LW, ls=NPJ_TARGET_DASH,
                dash_capstyle="butt")
        ax.plot(x, pred[:, j], color=c, lw=NPJ_TRACE_LW, solid_capstyle="butt")
        for s in starts_x[1:]:
            ax.axvline(s, color="0.55", lw=0.5, ls=(0, (1.5, 1.5)), zorder=0)
        ax.set_ylim(*_shared_ylim([pred[:, j], tgt[:, j]]))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
        _cycle_ticks(ax, n_cyc)
        ax.set_ylabel(f"{_cap(jnames[j])} (\u00b0)")
        if j < k - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (CPG cycles)")
    y_lab0 = H - _F4_TOP - top_block + 0.8
    for c, t, tier in zip(centers, lab2, tiers):
        fig.text((L + c / n_cyc * AW) / W, (y_lab0 + tier * tier_h) / H, t, ha="center",
                 va="bottom", fontsize=NPJ_TICK_SIZE, linespacing=1.0)
    fig.align_ylabels(axes)
    _save_npj(fig, out_dir, name)


def _moving_rms(err, h):
    """Centered moving RMS, 2h+1 steps, shrinking at the ends (never reaching past them)."""
    e2 = np.asarray(err, dtype=np.float64) ** 2
    c = np.r_[0.0, np.cumsum(e2)]
    i = np.arange(len(e2))
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, len(e2))
    return np.sqrt((c[hi] - c[lo]) / (hi - lo))


def steady_level(err, window, q=95.0):
    """A gait's steady-state error level for settling_times: the q-th percentile of the
    same centered moving RMS over a steady free run, ignoring half a window at each end."""
    h = max(int(window) // 2, 0)
    sm = _moving_rms(err, h)[h:len(err) - h]
    return float(np.percentile(sm, q)) if sm.size else float("nan")


def settling_times(err, starts, ends, tol, window, hold):
    """
    Settling time of each switch, in steps: the first step at which the smoothed error is
    inside the tolerance band and stays inside it for `hold` steps (or to the end of the
    segment, if fewer remain).

    err (n,): per-step RMS error over all joints against the gait active at that step.
    Segment k is [starts[k], ends[k]) and follows switch k; tol[k] is its tolerance band
    (the caller's: the new gait's steady level plus a fraction of the switch size). The
    error is smoothed by a centered moving RMS over `window` steps computed inside the
    segment only, so error from before the switch never enters. A switch that never
    meets the condition is censored (None).
    """
    out = []
    h = max(int(window) // 2, 0)
    hold = max(int(hold), 1)
    for a, b, tl in zip(starts, ends, tol):
        sm = _moving_rms(err[a:b], h)
        n = len(sm)
        nxt = np.empty(n + 1, dtype=np.int64)              # next out-of-band step >= i
        nxt[n] = n
        for i in range(n - 1, -1, -1):
            nxt[i] = i if sm[i] > tl else nxt[i + 1]
        good = [i for i in range(n) if nxt[i] >= min(i + hold, n)]
        out.append(int(good[0]) if good and good[0] < n else None)
    return out


def fig_npj_settling(settle, wait, out_dir, name):
    """
    Side plot for 4b: per switch, steps from the command until the output has settled
    (switching at once, at any phase), next to the steps a controller that may only switch
    at a cycle start would wait for that same command. Box (median, quartiles, 5-95%
    whiskers) plus every switch as a dot.
    """
    W, H, L, AW, B, T = 36.0, 34.0, 9.0, 26.0, 9.5, 3.6
    fig = _new_fig(W, H)
    ax = _axes_mm(fig, W, H, L, B, AW, H - B - T)
    data = [np.asarray(settle, float), np.asarray(wait, float)]
    ax.boxplot(data, positions=[0, 1], widths=0.45, whis=(5, 95), showfliers=False,
               medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5),
               whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=1.2, color="0.45",
                   linewidths=0, zorder=3)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Switch at\nany phase", "Wait for\ncycle start"],
                       linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
    ax.set_ylabel("Time steps")
    ax.set_title("Settling time")
    _save_npj(fig, out_dir, name)


def fig_npj_gait_mix(panels, end_labels, mid_alphas, jnames, out_dir, name):
    """
    Panel 4c. A color bar for the blend weight alpha on top (gait vector
    (1 - alpha) * A + alpha * B), then one axes per shown alpha: one leg's joints, SNN
    output fed that gait vector (solid) against the same blend of the two gaits' targets
    (dashed), y shared. A swatch in alpha's color leads each axes title.

    panels: [(alpha, title, x (n,) cycles, pred (n, k), target (n, k)), ...];
    end_labels: (gait A label, gait B label) for the bar's ends.
    """
    W, H, L, AW = 46.0, FIG4_H, 9.5, 35.0
    BAR_BLOCK, BAR_H = 11.6, 1.8
    m = len(panels)
    ah = (H - _F4_TOP - BAR_BLOCK - _F4_BOT) / m - _F4_TITLE
    fig = _new_fig(W, H)
    # ── alpha bar: end gait names above, ticks and label below ──
    bar_y = H - _F4_TOP - 3.0 - BAR_H
    cax = _axes_mm(fig, W, H, L, bar_y, AW, BAR_H)
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=NPJ_ALPHA_CMAP,
               extent=(0, 1, 0, 1))
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_yticks([])
    ticks = sorted({0.0, 1.0, *mid_alphas})
    cax.set_xticks(ticks)
    cax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    cax.set_xlabel("Blend weight \u03b1", labelpad=1.0)
    fig.text(L / W, (bar_y + BAR_H + 0.5) / H, end_labels[0], ha="left", va="bottom",
             fontsize=NPJ_TICK_SIZE)
    fig.text((L + AW) / W, (bar_y + BAR_H + 0.5) / H, end_labels[1], ha="right",
             va="bottom", fontsize=NPJ_TICK_SIZE)
    # ── traces ──
    data = [_center(p, t) for _, _, _, p, t in panels]
    ylim = _shared_ylim([a for pt in data for a in pt])
    axes = []
    for i, ((a, title, x, _, _), (p, t)) in enumerate(zip(panels, data)):
        y = H - _F4_TOP - BAR_BLOCK - (i + 1) * (_F4_TITLE + ah)
        ax = _axes_mm(fig, W, H, L, y, AW, ah)
        axes.append(ax)
        _joint_traces(ax, x, p, t)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
        _cycle_ticks(ax, float(np.ceil(x[-1] - 1e-9)))
        ty = (y + ah + 0.8) / H
        fig.patches.append(mpl.patches.Rectangle(
            (L / W, ty), 1.6 / W, 1.6 / H, transform=fig.transFigure,
            facecolor=NPJ_ALPHA_CMAP(float(a)), edgecolor="none"))
        fig.text((L + 2.4) / W, ty, title, ha="left", va="bottom", fontweight="bold")
        if i < m - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (CPG cycles)")
    fig.text(1.0 / W, ((y + H - _F4_TOP - BAR_BLOCK - _F4_TITLE) / 2) / H,
             _ylabel_fig4(), rotation=90, ha="left", va="center")
    _save_npj(fig, out_dir, name)


def fig_npj_mix_rmse(alphas, rmse_net, out_dir, name):
    """
    Side plot for 4c: RMSE of the SNN output fed (1 - alpha) * A + alpha * B against the
    same blend of targets, per alpha (dots in alpha's color, joined).
    """
    W, H, L, AW, B, T = 38.0, 32.0, 9.0, 27.0, 7.0, 3.6
    fig = _new_fig(W, H)
    ax = _axes_mm(fig, W, H, L, B, AW, H - B - T)
    a = np.asarray(alphas, float)
    ax.plot(a, rmse_net, color="0.25", lw=NPJ_TRACE_LW, zorder=2)
    ax.scatter(a, rmse_net, s=9, c=[NPJ_ALPHA_CMAP(float(v)) for v in a], linewidths=0,
               zorder=3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.set_ylim(0, float(np.nanmax(rmse_net)) * 1.25)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.set_xlabel("Blend weight \u03b1")
    ax.set_ylabel("RMSE (\u00b0)")
    ax.set_title("RMSE vs. blend")
    _save_npj(fig, out_dir, name)