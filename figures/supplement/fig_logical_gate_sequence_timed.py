"""Supplementary figure: timed single-trial pulse sequence of the logical entangling gate.

Reconstructed from the ARTIQ experiment code for RID 112971, the error-detected Bell-state
populations of the main text (``LogicalGateQEC`` with its QEC options at their defaults:
OxSmooth gate, erasure detection, no parity analysis), via ``src.analysis.gate_sequence.pulse_timeline``
(2026-10-21 code version). The optional parity-analysis block is the one used in the
parity scans RIDs 112965 and 112968, which share the same settings and calibrations.
Starts at the end of sideband cooling and stops when Doppler recooling begins; shows the
accepted (non-erased) path. Horizontal positions are monotonic but not to scale.
All durations come from the ndscan overrides and the dataset archive of the RID 112971 HDF5.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from config import EXPORTS_DIR
from config.style import COLORS, FULL_WIDTH, apply_style, style_figure_text
from src.analysis.gate_sequence.pulse_timeline import US, build_timeline, load_gate_params_archive
from src.data.loader import fetch_experiment, load_experiment

FIGURE_ID = "supplement.fig_logical_gate_sequence_timed"
RID = 112971

# Display names follow the main-text diagram: shaped Phaser beam = Raman 1, SU-Servo beam = Raman 2.
LANE_NAMES = {"RF": "RF", "Raman 0": "Raman 1", "Raman 1": "Raman 2",
              "729": "729 nm", "397": "397 nm", "866": "866 nm", "PMT": "PMT gate"}
COLOR = {
    "RF": mcolors.to_hex(cmr.guppy(0.58)),
    "Raman 0": mcolors.to_hex(cmr.guppy(0.80)),
    "Raman 1": mcolors.to_hex(cmr.guppy(1.00)),
    "729": mcolors.to_hex(cmr.guppy(0.00)),
    "397": "#5D3A9B",
    "866": "#A50F15",
    "PMT": COLORS["sky_blue"],
}
INK, MUTED, RULE = "#283541", "#67727C", "#DCE1E5"
# Scanned parameters are shown as variables rather than the RID 107669 values.
SCANNED = {"gate half 1": r"$t_{\mathrm{loop}}$", "gate half 2": r"$t_{\mathrm{loop}}$"}
LABELS = {"Jz²(π)": r"$\hat{J}_z^2(\pi)$", "Jz² corr.": r"$\hat{J}_z^2$"}
# Each row shows only the lanes it uses: the coherent part (RF, Raman, 729 prep) on top,
# erasure conversion and readout (729, 397, 866, PMT) below.
ROW_LANES = (["RF", "Raman 0", "Raman 1", "729"], ["729", "397", "866", "PMT"])
H = 0.66
TOL = 0.5e-9


def _width(dt, inside_group):
    """Display width of a real-time interval: log-compressed, tighter inside pulse groups."""
    w = 0.16 + 0.34 * np.log10(1 + dt / (0.1 * US))
    return 0.35 * w if inside_group else w


def _unique(times):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > TOL:
            out.append(t)
    return out


def _spans(tl):
    """Ungrouped pulses and pulse groups, each as (start, end)."""
    spans = [(p.start, p.end) for p in tl.pulses if p.group is None]
    return spans + [tl.extent(group=g) for g in tl.groups]


def _layout(tl, t0, t1):
    """Edge times in [t0, t1] and their natural display positions."""
    pulses = [p for p in tl.pulses if t0 - TOL <= p.start < t1 - TOL]
    group_spans = [tl.extent(group=g) for g in tl.groups]
    edges = _unique([t0, t1] + [t for p in pulses for t in (p.start, p.end)])
    xs = [0.0]
    for a, b in zip(edges[:-1], edges[1:]):
        inside = any(s - TOL <= a and b <= e + TOL for s, e in group_spans)
        xs.append(xs[-1] + _width(b - a, inside))
    return pulses, edges, np.array(xs)


def _draw_row(ax, tl, t0, t1, lanes, skipped_gaps, width):
    Y = {lane: (len(lanes) - 1 - i) * 1.0 for i, lane in enumerate(lanes)}
    y_top, y_bot = Y[lanes[0]], Y[lanes[-1]]
    pulses, edges, xs = _layout(tl, t0, t1)
    xs *= width / xs[-1]
    group_spans = {g: tl.extent(group=g) for g in tl.groups}
    xmap = lambda t: np.interp(t, edges, xs)  # noqa: E731

    def text(x, y, s, **kw):
        kw.setdefault("fontsize", 5.6)
        ax.text(x, y, s, ha="center", va="center", color=kw.pop("color", INK), **kw)

    for lane in lanes:
        ax.hlines(Y[lane], xs[0], xs[-1], color=RULE, lw=0.6, zorder=1)
        ax.text(-0.25, Y[lane] + H / 2, LANE_NAMES[lane], ha="right", va="center",
                fontsize=6.5, color=INK, clip_on=False)

    # Sections: brackets on top, dashed background for optional blocks.
    for name in tl.sections:
        s, e = tl.extent(section=name)
        if s < t0 - TOL or s >= t1 - TOL:
            continue
        xa, xb = xmap(s), xmap(e)
        top = y_top + H + 0.95
        ax.plot([xa, xa, xb, xb], [top - 0.1, top, top, top - 0.1], color=MUTED, lw=0.7)
        title = name + (" (optional)" if name in tl.optional else "")
        text((xa + xb) / 2, top + 0.28, title, fontsize=7)
        if name in tl.optional:
            ax.add_patch(Rectangle((xa - 0.08, y_bot - 0.15), xb - xa + 0.16,
                                   top - y_bot + 0.05, facecolor="#F6F8FA",
                                   edgecolor="#C9D1D8", ls=(0, (3, 3)), lw=0.6, zorder=0))
            text((xa + xb) / 2, top + 0.62, f"if omitted, gap = {skipped_gaps[name] / US:.2f} µs",
                 fontsize=5.4, color=MUTED, style="italic")

    # Pulse groups: light band, short name above the pulses.
    for g, (s, e) in group_spans.items():
        if s < t0 - TOL or s >= t1 - TOL:
            continue
        members = [p for p in tl.pulses if p.group == g]
        xa, xb = xmap(s), xmap(e)
        low = min(Y[p.lane] for p in members)
        ax.add_patch(Rectangle((xa, low - 0.08), xb - xa, Y["729"] + H + 0.16 - low,
                               facecolor="#EEF1F4", edgecolor="none", zorder=0.2))
        m = g.split()[-1].replace("−", "-")
        label = (f"Composite π ({len(members)} pulses)" if g == "cp_robust"
                 else f"$m={m}$")
        text((xa + xb) / 2, Y["729"] + H + 0.38, label, fontsize=6)

    for p in pulses:
        xa, xb, y = xmap(p.start), xmap(p.end), Y[p.lane]
        color = COLOR[p.lane]
        if p.shape is not None:
            starts, frac = p.shape
            tx = np.repeat(xmap(p.start + np.r_[starts, p.duration]), 2)[1:-1]
            ty = y + H * np.repeat(frac, 2)
            ax.fill_between(tx, y, ty, color=color, alpha=0.22, lw=0, zorder=2)
            ax.plot(tx, ty, color=color, lw=0.9, zorder=3)
        else:
            ax.add_patch(Rectangle((xa, y), xb - xa, H, facecolor=color, edgecolor="none",
                                   alpha=0.2, zorder=2))
            ax.plot([xa, xa, xb, xb], [y, y + H, y + H, y], color=color, lw=0.8, zorder=3)
        if p.group is None and p.lane != "Raman 1":
            dur = f"{p.duration / US:.2f}"
            if p.label in SCANNED:
                label = SCANNED[p.label]
            elif p.label and p.lane != "PMT":
                label = f"{LABELS.get(p.label, p.label)}\n{dur}"
            else:
                label = dur
            text((xa + xb) / 2, y + H / 2, label, fontsize=5.6 if p.lane == "RF" else 5.4)

    # Solid boundaries at pulse / group edges; label every interval that is not a single pulse.
    spans = [(s, e) for s, e in _spans(tl) if t0 - TOL <= s < t1 - TOL]
    single = [(p.start, p.end) for p in pulses if p.group is None]
    lines = _unique([t0, t1] + [t for span in spans for t in span])
    bottom, top = y_bot - 0.55, y_top + H + 0.75
    for t in lines:
        ax.vlines(xmap(t), bottom + 0.3, top, color=MUTED, lw=0.4, alpha=0.4, zorder=0.5)
    level = 0
    for a, b in zip(lines[:-1], lines[1:]):
        if any(abs(s - a) < TOL and abs(e - b) < TOL for s, e in single):
            continue
        xa, xb = xmap(a), xmap(b)
        level = level + 1 if xb - xa < 0.42 else 0
        text((xa + xb) / 2, bottom + 0.12 - 0.26 * (level % 2), f"{(b - a) / US:.2f}",
             fontsize=5.4, color=MUTED)


def build_figure(save=True, output_dir=None):
    """Return the figure; export PDF and PNG to exports/supplement."""
    apply_style()
    load_experiment(RID, figure_id=FIGURE_ID)
    params = load_gate_params_archive(fetch_experiment(RID))
    tl = build_timeline(params)
    no_analysis = build_timeline(params, analysis=False)
    no_erasure = build_timeline(params, erasure=False)
    skipped_gaps = {
        "Parity analysis": no_analysis.extent(section="Erasure conversion")[0]
        - no_analysis.extent(section="Decode")[1],
        "Erasure conversion": no_erasure.extent(section="Readout")[0]
        - no_erasure.extent(section="Parity analysis")[1],
    }

    split = tl.extent(section="Parity analysis")[1]
    rows = [(0.0, split), (split, tl.t)]
    width = max(_layout(tl, a, b)[2][-1] for a, b in rows)
    n = len(ROW_LANES[0])
    y_lo, y_hi = -0.95, n - 1 + H + 2.0
    fig, axes = plt.subplots(2, 1, figsize=(FULL_WIDTH, 3.8))
    for ax, (a, b), lanes in zip(axes, rows, ROW_LANES):
        _draw_row(ax, tl, a, b, lanes, skipped_gaps, width)
        ax.set(xlim=(-0.12, width + 0.12), ylim=(y_lo, y_hi))
        ax.set_axis_off()
    axes[0].text(0, n - 1 + H + 1.62, "SBC end", ha="left", fontsize=6, color=MUTED)
    axes[1].text(width, n - 1 + H + 1.62, "Doppler recool →", ha="right",
                 fontsize=6, color=MUTED)
    axes[1].text(0, y_lo + 0.03, "Gap labels and pulse durations in µs; "
                 "horizontal axis not to scale.", fontsize=5.6, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.065, right=0.995, top=0.999, bottom=0.012, hspace=0.0)
    style_figure_text(fig)
    print(f"Trial length (SBC end to Doppler recool): {tl.t / US:.2f} µs")

    if save:
        folder = Path(output_dir) if output_dir is not None else EXPORTS_DIR / "supplement"
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            path = folder / f"fig_logical_gate_sequence_timed.{ext}"
            with plt.rc_context({"savefig.bbox": None}):
                fig.savefig(path, dpi=600)
            print(f"Exported: {path}")
    return fig, tl


if __name__ == "__main__":
    build_figure()
