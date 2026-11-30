"""Methods figure: implementation and tune-up of the multilevel entangling gate.

Gate tune-up data are from 2 Nov 2026 (RIDs 120602-120615); panel (f) uses the SSB pool and its error budget. Repeated scan points are
pooled as integer counts with binomial errors before any fit (``src.analysis.calibrations.entangling_gate_tuneup``).

Panels:
  (a) Drive of one gate on the wall clock (settings and archived calibrations of RID 120615):
      two-beam Raman Rabi frequency of each loop and the adiabatic detuning ramp, with the
      RF spin-echo π pulse between the loops (axis broken in the middle of the pulse). The
      programmed sin² ramp is on the power of one beam, so the two-beam Rabi frequency
      ramps as sin.
  (b) Physical-qubit gate tune-up (RIDs 120604, 120603, 120602 for |m| = 1/2, 3/2, 5/2):
      P_0, P_1, P_2 versus loop duration, with a joint fit sharing one phase rate
      (phase ∝ Δm² t²); dashed line at the joint gate time.
  (c) Entangling power of exp(-iθ J_z⊗J_z) on two uniform superpositions of d levels:
      entanglement entropy versus θ; the maximum log₂ d is reached at θ = 2π/d. Annotated:
      the maximally entangling point for J = 5/2 (θ = π/3) and the logical-gate operating
      point θ = π (the gate exp(-iπ/2 (Jz1+Jz2)²) equals exp(-iπ Jz⊗Jz) up to local Jz²
      terms), where the entropy is exactly 1 bit.
  (d) Logical gate-time tune-up (RID 120613): populations (top) and erasure fraction
      (bottom) versus loop duration, with the ideal-gate fit. The grey band marks the span
      of the fine scan (RID 120614), whose fitted gate time is the dashed line.
  (e) J_z² correction tune-up (RID 120615): erasure fraction versus the correction angle,
      with model fit and 1σ band; dotted line at the fitted optimum.
  (f) Error-detected SSB error per gate as the SSB pool accumulates (69 blocks, RIDs
      147781-155626; ``src.analysis.benchmarking.ssb.cumulative_error``), against the number of
      trials attempted at all gate counts. Line and band: two-offset estimator and its 1σ
      error on the first k blocks, from the first block (fixed y range); marker: all 69 blocks. Grey horizontal band: the summed error-budget one-standard-deviation range.
  (g) SLERB trial (ARTIQ ``GateSLERB``, variable-length series; quoted run 17-18 Nov 2026, RIDs 142296-145538;
      the gate phases drawn are those of a recorded l = 3 trial): encode |00>, then the n gates of the
      l random Cliffords and the inversion, each followed by an erasure check, with a collective
      logical Z rotation wherever the gate phase changes. Nothing else is played, so the number of
      checks and the duration grow with l. Decode, a pi pulse when the ideal state is |11> (so every
      ideal outcome is both ions bright), final check, readout. One row per qubit: everything acts on
      each ion alike except G, which spans both.
  (h) SSB trial (``GateHistoricalFixedSSB``, SSB block layout): the same boundaries around
      16 fixed slots [C, E, slot, E]; n - 2 = 0, 8 or 16 slots hold a gate at random, and the empty
      slots take no time. Clifford and check counts do not depend on n. Eight of the 16 slots are
      drawn (the first and last four, slot pattern illustrative). SLERB strip: n = 6 gates. Not to time scale.

Generates:
  - exports/methods/fig_entangling_gate_implementation.pdf
  - exports/methods/fig_entangling_gate_implementation.png
"""

from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

from config import EXPORTS_DIR
from config.style import (COLORS, FULL_WIDTH, LOGICAL_STYLES, add_break_marks, add_panel_label, apply_style,
                          style_data_axes)
from src.analysis.gate_sequence.applied_waveform import _detuning_hz
from src.analysis.gate_sequence.pulse_timeline import (ERASURE_LINES, ArchiveValues, GateParams, build_timeline,
                                              smooth_gate_fraction)
from src.analysis.calibrations.entangling_gate_tuneup import (
    PREFIX,
    JointQubitFit,
    LogicalTimeFit,
    fit_joint_qubit_tuneup,
    fit_logical_gate_time,
    fit_logical_gate_time_pooled,
    pool_counts,
    splice_pooled,
)
from src.analysis.calibrations.jz2_erasure import Jz2ErasureFitResult, analyze_jz2_erasure_experiment
from src.data.pooling import PooledChannel
from src.analysis.benchmarking.ssb import FIG2_POOL, cumulative_error
from src.analysis.error_budget.ssb_budget import build_ssb_budget
from src.data.loader import load_experiment

FIGURE_ID = "methods.fig_entangling_gate_implementation"
QUBIT_TUNEUP_RIDS = {0.5: 120604, 1.5: 120603, 2.5: 120602}  # |m| -> RID (qubit_state 2, 1, 0)
LOGICAL_TIME_RID = 120613
LOGICAL_TIME_FINE_RID = 120614
SCHEDULE_RID = 120615  # gate settings and archived calibrations for panel a
CORRECTION_SCAN_RID = 107604  # representative full-turn scan (E_min ~ 11%); 47.24 µs loop, 9.0/1.2 ramp

RAMAN_COLOR = "#2C7FB8"
RF_COLOR = "#8066AF"
CLIFFORD_COLOR = "#BF5C1C"  # main-text sequence (Fig. 3e)
POP_COLORS = {"P_0": COLORS["blue"], "P_1": "#888888", "P_2": COLORS["vermillion"]}
ERASURE_COLOR = COLORS["green"]
SSB_COLOR = LOGICAL_STYLES["error_detected"]["color"]
MARKER = dict(fmt="o", ms=1.8, elinewidth=0.5, capsize=0, mew=0, zorder=3)


# ---------------------------------------------------------------------------
# Gate drive on the wall clock
# ---------------------------------------------------------------------------
def gate_schedule(rid: int = SCHEDULE_RID) -> Dict[str, float]:
    """Loop settings and wall-clock loop/RF-echo times (s) of a run.

    Rebuilds the entangling-gate section of the trial timeline from the run's own
    parameters and archived calibrations (RF π time, amplitude LUT). Times are relative
    to the start of the first Raman loop.
    """
    run = load_experiment(rid, figure_id=FIGURE_ID)
    s = {k: float(run.params[PREFIX + k]) for k in ("pulse_time", "ramp_frac", "min_det", "max_det")}
    ds = ArchiveValues(run.file_path)
    p = GateParams(
        pulse_time=s["pulse_time"], ramp_frac=s["ramp_frac"], jz2_corr_angle=0.0,
        carrier_pi=float(ds["lines.Carrier.pi_time"]), rf_pi=float(ds["lines.Zeeman_D52.pi_time"]),
        erasure_pis=tuple((m, float(ds[f"lines.{line}.pi_time"])) for m, line in ERASURE_LINES),
        detect=float(ds["time.detect"]), detect_2br=float(ds["time.detect_2br"]),
        jz2_theta_single=np.asarray(ds["lines.raman0.interpolations.jz2.theta"])
        / int(ds["lines.raman0.interpolations.jz2.n_pulses"]),
        jz2_time=np.asarray(ds["lines.raman0.interpolations.jz2.time"]),
        amp_lut=np.asarray(ds["lines.raman0.interpolations.jz2_amp.amp"]),
        amp_lut_fraction=np.asarray(ds["lines.raman0.interpolations.jz2_amp.rabi_fraction"]),
        raman0_amplitude=float(ds["lines.raman0.amplitude"]),
    )
    pulses = [q for q in build_timeline(p).pulses if q.section == "Logical entangling gate"]
    loops = [q for q in pulses if q.label in ("gate half 1", "gate half 2")]
    rf = next(q for q in pulses if q.label == "π")
    t0 = loops[0].start
    s.update(loop2_start=loops[1].start - t0, rf_start=rf.start - t0, rf_end=rf.end - t0)
    return s


def plot_waveform(axes: Dict[str, plt.Axes], s: Dict[str, float]) -> None:
    """Panel (a): Raman Rabi frequency and detuning of both loops around the RF echo."""
    t_loop = s["pulse_time"]
    times, power = smooth_gate_fraction(t_loop, s["ramp_frac"])
    rabi = np.sqrt(power)  # sin² power ramp on one beam -> sin ramp of the two-beam Rabi frequency
    detuning = _detuning_hz(times, t_loop, s["ramp_frac"], s["min_det"], s["max_det"]) / 1e3
    on = power > 0
    us = 1e6
    pad = 4.0
    lims = {1: (-2.0, s["rf_start"] * us + pad), 2: (s["rf_end"] * us - pad, (s["loop2_start"] + t_loop) * us + 2.0)}
    for k, start in ((1, 0.0), (2, s["loop2_start"])):
        ax_amp, ax_det = axes[f"amp{k}"], axes[f"det{k}"]
        t = (start + times) * us
        ax_amp.fill_between(t, 0, rabi, step="post", color=RAMAN_COLOR, alpha=0.25, lw=0)
        ax_amp.step(t, rabi, where="post", color=RAMAN_COLOR, lw=0.9)
        ax_det.plot(t[on], detuning[on], color=RAMAN_COLOR, lw=1.0)
        for ax in (ax_amp, ax_det):
            ax.axvspan(s["rf_start"] * us, s["rf_end"] * us, color=RF_COLOR, alpha=0.18, lw=0)
            style_data_axes(ax)
            ax.set_xlim(*lims[k])
        ax_amp.set_ylim(0, 1.15)
        ax_amp.set_yticks([0, 0.5, 1])
        ax_amp.tick_params(labelbottom=False)
        ax_det.set_ylim(0, 1.15 * detuning.max())
    axes["det1"].set_xticks([0, 25, 50])
    axes["det2"].set_xticks([125, 150])
    add_break_marks(axes["amp1"], axes["amp2"])
    add_break_marks(axes["det1"], axes["det2"])
    axes["amp1"].text(0.5 * t_loop * us, 1.1, "Loop 1", ha="center", va="bottom", fontsize=6,
                      transform=axes["amp1"].get_xaxis_transform())
    axes["amp2"].text((s["loop2_start"] + 0.5 * t_loop) * us, 1.1, "Loop 2", ha="center", va="bottom",
                      fontsize=6, transform=axes["amp2"].get_xaxis_transform())
    axes["amp1"].text(1.0, 1.1, r"RF $\pi$", ha="center", va="bottom", fontsize=6, color=RF_COLOR,
                      transform=axes["amp1"].transAxes)
    axes["amp1"].set_ylabel(r"$\Omega/\Omega_{\max}$")
    axes["det1"].set_ylabel(r"$|\delta|/2\pi$ (kHz)")
    fig = axes["det1"].figure
    l, r = axes["det1"].get_position(), axes["det2"].get_position()
    fig.text(0.5 * (l.x0 + r.x1), l.y0 - 0.05, "Time (µs)", ha="center", va="top")


# ---------------------------------------------------------------------------
# Data panels
# ---------------------------------------------------------------------------
def _pooled_errorbar(ax, pc, color, scale=1.0, faint=False, ms=1.8):
    ok = pc.n > 0
    ax.errorbar(pc.x[ok] * scale, pc.p[ok], yerr=pc.err[ok], color=color, alpha=0.55 if faint else 1.0,
                **{**MARKER, "ms": ms})


def plot_qubit_tuneups(axes: Dict[float, plt.Axes], fit: JointQubitFit) -> None:
    """Panel (b): stacked qubit-gate scans with the joint fit."""
    t = np.linspace(0, fit.t_scale, 800)
    for m, ax in axes.items():
        pooled = fit.pooled[m]
        for ch in ("P_1", "P_0", "P_2"):
            _pooled_errorbar(ax, pooled[ch], POP_COLORS[ch], 1e6, faint=ch == "P_1", ms=1.3)
        q0, q2 = fit.populations(m, t)
        ax.plot(t * 1e6, q0, color=POP_COLORS["P_0"], lw=0.7, zorder=2)
        ax.plot(t * 1e6, q2, color=POP_COLORS["P_2"], lw=0.7, zorder=2)
        ax.axvline(fit.gate_time * 1e6, color=COLORS["gray"], ls="--", lw=0.6, zorder=1)
        style_data_axes(ax)
        ax.set_xlim(0, 60)
        ax.set_ylim(-0.08, 1.08)
        ax.set_yticks([0, 1])
        label = {0.5: "1/2", 1.5: "3/2", 2.5: "5/2"}[m]
        ax.text(1.03, 0.5, rf"$|m|={label}$", transform=ax.transAxes, rotation=270,
                ha="left", va="center", fontsize=5.5)
        if m != 2.5:
            ax.tick_params(labelbottom=False)
    axes[2.5].set_xlabel("Loop duration (µs)")
    axes[1.5].set_ylabel("Population")


def plot_entanglement(ax: plt.Axes) -> None:
    """Panel (c): entropy for exp[-iθ(Jz1 − Jz2)²], plotted against |θ|/π."""
    thetas = np.linspace(0, 1.12 * np.pi, 800)
    colors = {2: "#9ECAE1", 3: "#6BAED6", 4: "#3182BD", 6: "#08306B"}
    for z, (d, c) in enumerate(colors.items()):  # d = 2 drawn on top
        zorder = 10 - z
        ax.plot(thetas / (2 * np.pi), entanglement_entropy(d, thetas), color=c,
                lw=1.0 if d == 6 else 0.8, label=f"{d}", zorder=zorder)
        ax.plot([1 / d], [np.log2(d)], marker="o", ms=2.2, color=c, zorder=zorder + 0.5)
    # The entropy calculation uses the magnitude of the cross-phase coefficient,
    # 2|θ|. The first d=6 maximum is at |θ|=π/6 and the logical gate is at π/2.
    dark = colors[6]
    ax.plot([0.5], [1.0], marker="D", ms=2.8, mfc="white", mec=dark, mew=0.8, zorder=12)
    arrow = dict(arrowstyle="-|>", lw=0.5, color=dark, shrinkA=0.5, shrinkB=2.0, mutation_scale=5)
    ax.annotate("Maximal,\n" r"$J=5/2$", xy=(1 / 6, np.log2(6)), xytext=(0.31, 3.05), ha="center",
                va="center", fontsize=5.5, color=dark, linespacing=1.35, arrowprops=arrow)
    ax.annotate("Logical\ngate", xy=(0.5, 1.0), xytext=(0.4, 0.3), ha="center", va="center",
                fontsize=5.5, color=dark, linespacing=0.95, arrowprops=arrow)
    style_data_axes(ax)
    ax.set_xlim(0, 0.56)
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xticks([0, 1 / 6, 1 / 3, 1 / 2])
    ax.set_xticklabels(["0", r"$\pi/6$", r"$\pi/3$", r"$\pi/2$"])
    ax.set_xticks([1 / 4], minor=True)
    ax.set_xlabel(r"$|\theta|$ (rad)")
    ax.set_ylabel("Entropy (bits)")
    ax.legend(title=r"$d$", loc="upper left", ncol=2, handlelength=0.9, columnspacing=0.6,
              handletextpad=0.3, labelspacing=0.15, borderaxespad=0.25, fontsize=5.5, title_fontsize=5.5)


def plot_logical_time(ax_pop: plt.Axes, ax_er: plt.Axes, fit: LogicalTimeFit) -> None:
    """Panel (d): logical gate-time scan (fine scan spliced in); populations above, erasure below."""
    t = np.linspace(15e-6, 95e-6, 800)
    f0, f2, fe = fit.curves(t)
    for ax in (ax_pop, ax_er):
        ax.axvline(fit.gate_time * 1e6, color=COLORS["gray"], ls="--", lw=0.6, zorder=1)
        style_data_axes(ax)
        ax.set_xlim(15, 95)
    for ch in ("P_1", "P_0", "P_2"):
        _pooled_errorbar(ax_pop, fit.pooled[ch], POP_COLORS[ch], 1e6, faint=ch == "P_1")
    ax_pop.plot(t * 1e6, f0, color=POP_COLORS["P_0"], lw=0.9, zorder=2)
    ax_pop.plot(t * 1e6, f2, color=POP_COLORS["P_2"], lw=0.9, zorder=2)
    _pooled_errorbar(ax_er, fit.pooled["Erasure"], ERASURE_COLOR, 1e6)
    ax_er.plot(t * 1e6, fe, color=ERASURE_COLOR, lw=0.9, zorder=2)
    ax_pop.set_ylim(-0.04, 1.06)
    ax_pop.set_yticks([0, 0.5, 1])
    ax_pop.set_ylabel("Population")
    ax_pop.tick_params(labelbottom=False)
    ax_er.set_ylim(0, 0.8)
    ax_er.set_yticks([0, 0.4, 0.8])
    ax_er.set_ylabel("Erasure")
    ax_er.set_xlabel("Loop duration (µs)")


def fit_correction_scan(run) -> Tuple[Jz2ErasureFitResult, PooledChannel]:
    """Pooled-count fit with model-based binomial weights (``analyze_jz2_erasure_experiment``)."""
    return analyze_jz2_erasure_experiment(run), pool_counts(run, "Erasure")


def plot_correction_scan(ax: plt.Axes, fit: Jz2ErasureFitResult, pc) -> None:
    """Panel (e): pooled erasure fraction versus J_z² correction angle (rad, in units of π)."""
    lo, hi = pc.x.min() - 0.02, pc.x.max() + 0.02
    xd, yd, ed = fit.get_dense_curve(num_points=600, x_range=(lo, hi))
    to_pi = 2.0  # turns -> units of π
    ax.fill_between(xd * to_pi, np.clip(yd - ed, 0, 1), np.clip(yd + ed, 0, 1), color=ERASURE_COLOR,
                    alpha=0.25, lw=0)
    ax.plot(xd * to_pi, yd, color=ERASURE_COLOR, lw=0.9, zorder=2)
    ok = pc.n > 0
    ax.errorbar(pc.x[ok] * to_pi, pc.p[ok], yerr=pc.err[ok], color=ERASURE_COLOR, **{**MARKER, "ms": 2.4})
    ax.axvline(fit.x0 * to_pi, color=COLORS["gray"], ls=":", lw=0.7, zorder=1)
    style_data_axes(ax)
    ax.set_xlim(lo * to_pi, hi * to_pi)
    ax.set_ylim(0, 1.05)
    step = 0.5 if (hi - lo) * to_pi > 1.0 else 0.25
    ticks = np.arange(0, hi * to_pi + 1e-9, step)
    labels = {0: "0", 0.25: r"$\pi/4$", 0.5: r"$\pi/2$", 0.75: r"$3\pi/4$", 1.0: r"$\pi$",
              1.5: r"$3\pi/2$", 2.0: r"$2\pi$"}
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[round(t, 2)] for t in ticks])
    ax.set_xticks(np.arange(0, hi * to_pi + 1e-9, step / 2), minor=True)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(r"$\hat{J}_z^2$ correction $\phi_c$ (rad)")
    ax.set_ylabel("Erasure fraction")


def plot_ssb_convergence(ax: plt.Axes, pool: str = FIG2_POOL) -> None:
    """Panel (f): SSB error per gate as the SSB pool accumulates, against trials attempted.

    Line and band: the two-offset estimator (binomial maximum likelihood of q = 1 - a_t F^m over
    m = 0, 8, 16, one offset per readout target) on the first k blocks in run order, with its
    1 sigma error. x: every trial attempted in those blocks, at all three gate counts, accepted or
    not, from the first block on.
    Marker: the full pool. The y range is fixed; the first blocks' estimates and band run off it.
    """
    prediction = build_ssb_budget()["prediction"]["detected"]
    ax.axhspan(prediction["low"] * 1e4, prediction["high"] * 1e4,
               color="0.45", alpha=0.20, linewidth=0, zorder=0.5, label="Error budget")
    rows = cumulative_error(pool, min_blocks=1)
    trials = np.array([r["attempted"] for r in rows]) / 1e6
    error = np.array([r["error"] for r in rows]) * 1e4
    sigma = np.array([r["sigma"] for r in rows]) * 1e4
    ax.fill_between(trials, np.maximum(error - sigma, 0.0), error + sigma, color=SSB_COLOR, alpha=0.18, linewidth=0)
    ax.plot(trials, error, color=SSB_COLOR, lw=0.9)
    row = rows[-1]
    ax.errorbar(row["attempted"] / 1e6, row["error"] * 1e4, yerr=row["sigma"] * 1e4, fmt="o", color=SSB_COLOR,
                mfc=SSB_COLOR, mec=SSB_COLOR, mew=0.8, ms=3.0, elinewidth=0.7, capsize=0, zorder=4)
    ax.axhline(prediction["value"] * 1e4, color="0.40", lw=0.65, ls="--", zorder=0.8)
    ax.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.4)
    ax.set_xlim(0, 0.72)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.set_xlabel(r"SSB trials attempted ($10^6$)")
    ax.set_ylabel(r"Error per gate ($10^{-4}$)")
    style_data_axes(ax)


def entanglement_entropy(d: int, thetas: np.ndarray) -> np.ndarray:
    """Entropy (bits) of exp(-iθ Jz⊗Jz)|+⟩|+⟩ with |+⟩ the uniform superposition of d levels."""
    m = np.arange(d) - (d - 1) / 2
    out = []
    for theta in thetas:
        psi = np.exp(-1j * theta * np.outer(m, m)) / d
        s = np.linalg.svd(psi, compute_uv=False) ** 2
        s = s[s > 1e-15]
        out.append(float(-np.sum(s * np.log2(s))))
    return np.asarray(out)


# ---------------------------------------------------------------------------
# Block kinds of the benchmarking sequences: label, colour, width (block units).
SEQ_BLOCKS = {
    "rf": (r"$\pi/2$", RF_COLOR, 1.7),
    "flip": (r"$\pi$", RF_COLOR, 1.0),
    "C": ("C", CLIFFORD_COLOR, 1.0),
    "G": ("G", RAMAN_COLOR, 1.0),
    "E": ("E", COLORS["sky_blue"], 1.0),
    "Z": ("Z", CLIFFORD_COLOR, 1.0),
    "echo": (r"$\pi$", RF_COLOR, 1.0),
    "dots": (r"$\cdots$", "#283541", 1.2),
    "slot": ("", "#9AA3AD", 1.0),
    "detect": ("", COLORS["sky_blue"], 1.6),  # drawn as a measurement meter
}
SEQ_JOINT = ("G", "slot")  # one block across both qubits: the 2Q gate and the slots that may hold it
SEQ_ROW_H, SEQ_ROW_GAP = 0.7, 0.12  # one row per qubit
SEQ_BLOCK_TOP = 2 * SEQ_ROW_H + SEQ_ROW_GAP
SSB_SLOT_PATTERN = (False, True, True, False, True, False, False, True)  # drawn slots (illustrative)
SSB_SLOTS = 16  # 16 fixed slots, m = 0, 8, 16


def _boundaries(body_title: str, body: list) -> list:
    """Sections of a benchmarking trial around its body blocks."""
    return [("Encode", ["rf"]), ("Prepare", ["C", "G", "C"]), (body_title, body),
            ("Recover", ["C", "G", "C"]), ("Decode", ["rf"]), ("Readout", ["flip", "E", "detect"])]


SEQ_Y_RANGE = (-0.05, 2.45)  # qubit rows from 0, section brackets and titles above them


SLERB_GATE_PHASES = (0, 0, 0, 1, 3, 0)  # a recorded l = 3 trial: Cliffords 0, 5, 6 and inversion 13


def slerb_sequence(phases: Tuple[int, ...] = SLERB_GATE_PHASES) -> list:
    """SLERB trial (``slerb_programs.draw_programs``, plain mode: a check after every gate, no filler).

    ``phases`` are the gate phase indices k (drive phase k x 45 degrees) in time order. Frame
    pulses are merged as in ``merge_frames``: one logical Z rotation of (k_prev - k) pi/4 before a
    gate whose phase differs from the previous one, none where it does not, and the opening and
    closing rotations -k_first pi/4 and +k_last pi/4.
    """
    gates, previous = [], 0
    for k in phases:
        gates += (["Z"] if k != previous else []) + ["G", "E"]
        previous = k
    gates += ["Z"] if previous != 0 else []
    return [("Encode", ["rf"]),
            (rf"$n$ gates, a check after each ($n={len(phases)}$ shown)", gates),
            ("Decode", ["rf"]), ("Readout", ["flip", "E", "detect"])]


def ssb_sequence(pattern: Tuple[bool, ...] = SSB_SLOT_PATTERN) -> list:
    """SSB trial (``logical_ssb_historical_fixed_programs``): fixed slots, some holding a gate."""
    slots = [[b for b in ("C", "E", "G" if filled else "slot", "E")] for filled in pattern]
    half = len(slots) // 2
    body = [b for slot in slots[:half] for b in slot] + ["dots"] + [b for slot in slots[half:] for b in slot]
    title = f"{SSB_SLOTS} slots, $n-2$ filled at random ($n=2,10,18$; {len(pattern)} of {SSB_SLOTS} slots drawn)"
    return _boundaries(title, body)


def _sequence_width(sections: list, gap: float = 0.14, section_gap: float = 0.8) -> float:
    return sum(sum(SEQ_BLOCKS[k][2] + gap for k in blocks) - gap + section_gap
               for _, blocks in sections) - section_gap


def _draw_block(ax: plt.Axes, x: float, kind: str, y: float = 0.0, h: float = 1.0) -> float:
    """Draw one sequence block with its left edge at ``x``; return its width."""
    label, color, width = SEQ_BLOCKS[kind]
    if kind == "dots":
        ax.text(x + width / 2, y + h / 2, label, ha="center", va="center", fontsize=7.0, color=color, zorder=3)
        return width
    dashed = kind in ("slot", "flip")
    ax.add_patch(Rectangle((x, y), width, h, facecolor=mcolors.to_rgba(color, 0.0 if kind == "slot" else 0.2),
                           edgecolor=color, lw=0.7, ls=(0, (2, 1.4)) if dashed else "-", zorder=2))
    ax.text(x + width / 2, y + h / 2, label, ha="center", va="center", fontsize=5.5, color="#283541", zorder=3)
    if kind == "detect":
        _draw_meter(ax, x + width / 2, y + 0.24 * h)
    return width


def _draw_meter(ax: plt.Axes, x: float, y: float, radius: float = 0.052) -> None:
    """Circuit measurement symbol: an arc (``radius`` in inches) and needle pivoting on (x, y)."""
    box = ax.get_window_extent()
    x_per_in = np.ptp(ax.get_xlim()) * ax.figure.dpi / box.width  # round on the page, not in data units
    y_per_in = np.ptp(ax.get_ylim()) * ax.figure.dpi / box.height
    t = np.linspace(0, np.pi, 40)
    ax.plot(x + radius * x_per_in * np.cos(t), y + radius * y_per_in * np.sin(t), color="#283541", lw=0.55, zorder=3)
    reach = 1.3 * radius
    ax.plot([x, x + reach * x_per_in * np.cos(np.pi / 3)], [y, y + reach * y_per_in * np.sin(np.pi / 3)],
            color="#283541", lw=0.55, zorder=3)


def _draw_step(ax: plt.Axes, x: float, kind: str) -> float:
    """Draw one step of the trial, across both qubit rows or once on each; return its width."""
    if kind in SEQ_JOINT or kind == "dots":
        return _draw_block(ax, x, kind, h=SEQ_BLOCK_TOP)
    _draw_block(ax, x, kind, y=SEQ_ROW_H + SEQ_ROW_GAP, h=SEQ_ROW_H)
    return _draw_block(ax, x, kind, h=SEQ_ROW_H)


def plot_sequence(ax: plt.Axes, sections: list, name: str, x_max: float) -> float:
    """Draw a benchmarking trial as two qubit rows of blocks, with section brackets; return its width."""
    gap, section_gap = 0.14, 0.8
    ax.set_xlim(0, x_max + 0.1)  # margin keeps the last block's edge from being clipped
    ax.set_ylim(*SEQ_Y_RANGE)
    x = 0.0
    for title, blocks in sections:
        start = x
        for kind in blocks:
            x += _draw_step(ax, x, kind) + gap
        end = x - gap
        bracket = SEQ_BLOCK_TOP + 0.14
        ax.plot([start, start, end, end], [bracket, bracket + 0.16, bracket + 0.16, bracket], color="#67727C",
                lw=0.6, zorder=1)
        ax.text((start + end) / 2, bracket + 0.28, title, ha="center", va="bottom", fontsize=5.8, color="#283541")
        x = end + section_gap
    ax.text(-1.5, SEQ_BLOCK_TOP / 2, name, ha="right", va="center", fontsize=6.5)
    for label, y in (("$q_1$", SEQ_ROW_H + SEQ_ROW_GAP), ("$q_2$", 0.0)):
        ax.text(-0.3, y + SEQ_ROW_H / 2, label, ha="right", va="center", fontsize=5.8, color="#283541")
    ax.axis("off")
    return x - section_gap


def plot_sequence_key(ax: plt.Axes, x_right: float) -> None:
    """Key for the block letters, two rows level with the qubit rows, right-aligned to ``x_right``."""
    h = SEQ_ROW_H
    rows = ((SEQ_ROW_H + SEQ_ROW_GAP, (("G", "2Q entangling gate"), ("Z", "Logical Z rotation"),
                                       ("C", "1Q logical Clifford"))),
            (0.0, (("E", "Erasure check"), ("slot", "Empty slot"), ("flip", "If needed"))))
    # columns aligned across the rows, each as wide as its widest entry
    widths = [max(SEQ_BLOCKS[row[i][0]][2] + 0.3 + 0.31 * len(row[i][1]) for _, row in rows)
              for i in range(len(rows[0][1]))]
    x0 = x_right - (sum(widths) + 0.9 * (len(widths) - 1))
    for y, entries in rows:
        x = x0
        for (kind, text), column in zip(entries, widths):
            width = _draw_block(ax, x, kind, y=y, h=h)
            ax.text(x + width + 0.3, y + h / 2, text, ha="left", va="center", fontsize=5.6, color="#283541")
            x += column + 0.9


def build_figure(save: bool = True, output_dir: Optional[Path] = None) -> plt.Figure:
    """Build and export the entangling-gate implementation Methods figure."""
    apply_style()
    sched = gate_schedule()
    qubit_fit = fit_joint_qubit_tuneup({m: load_experiment(r, figure_id=FIGURE_ID)
                                        for m, r in QUBIT_TUNEUP_RIDS.items()})
    coarse = fit_logical_gate_time(load_experiment(LOGICAL_TIME_RID, figure_id=FIGURE_ID))
    fine = fit_logical_gate_time(load_experiment(LOGICAL_TIME_FINE_RID, figure_id=FIGURE_ID))
    spliced = fit_logical_gate_time_pooled(splice_pooled(coarse.pooled, fine.pooled))
    corr, corr_pc = fit_correction_scan(load_experiment(CORRECTION_SCAN_RID, figure_id=FIGURE_ID))

    # The panels keep their physical size; the sequence strips add height below them.
    base_h, seq_h = 4.1, 1.15
    fig_h = base_h + seq_h
    scale = base_h / fig_h

    def row_y(y: float) -> float:
        return y * scale + seq_h / fig_h

    fig = plt.figure(figsize=(FULL_WIDTH, fig_h))
    top, bot = (row_y(0.94), row_y(0.655)), (row_y(0.505), row_y(0.1))
    # (a) narrow broken-axis drive
    w1 = sched["rf_start"] * 1e6 + 6.0
    w2 = sched["loop2_start"] * 1e6 + sched["pulse_time"] * 1e6 + 2.0 - (sched["rf_end"] * 1e6 - 4.0)
    gs_a = fig.add_gridspec(2, 2, left=0.065, right=0.375, top=top[0], bottom=top[1], hspace=0.12,
                            wspace=0.04, width_ratios=[w1, w2])
    axes_a = {"amp1": fig.add_subplot(gs_a[0, 0]), "amp2": fig.add_subplot(gs_a[0, 1])}
    axes_a["det1"] = fig.add_subplot(gs_a[1, 0], sharex=axes_a["amp1"])
    axes_a["det2"] = fig.add_subplot(gs_a[1, 1], sharex=axes_a["amp2"])
    # (b) compressed stacked qubit tune-ups
    gs_b = fig.add_gridspec(3, 1, left=0.45, right=0.715, top=top[0], bottom=top[1], hspace=0.1)
    axes_b = {m: fig.add_subplot(gs_b[i]) for i, m in enumerate((0.5, 1.5, 2.5))}
    for m in (0.5, 1.5):
        axes_b[m].sharex(axes_b[2.5])
    # (c) square entropy panel
    ax_c = fig.add_axes([0.815, top[1], 0.17, top[0] - top[1]])
    # (d) logical time: populations over erasure; (e) J_z² correction
    gs_d = fig.add_gridspec(2, 1, left=0.065, right=0.355, top=bot[0], bottom=bot[1],
                            height_ratios=[1.6, 1], hspace=0.08)
    ax_d_pop, ax_d_er = fig.add_subplot(gs_d[0]), fig.add_subplot(gs_d[1])
    ax_d_pop.sharex(ax_d_er)
    ax_e = fig.add_axes([0.44, bot[1], 0.15, bot[0] - bot[1]])
    # (f) SSB error per gate as the pool accumulates
    ax_f = fig.add_axes([0.675, bot[1], 0.305, bot[0] - bot[1]])
    # (g, h) SLERB and SSB trials, on a common block scale
    seq_left, seq_w, strip_h = 0.094, 0.896, 0.5 / fig_h
    ax_g = fig.add_axes([seq_left, 0.58 / fig_h, seq_w, strip_h])
    ax_h = fig.add_axes([seq_left, 0.02 / fig_h, seq_w, strip_h])

    plot_waveform(axes_a, sched)
    plot_qubit_tuneups(axes_b, qubit_fit)
    plot_entanglement(ax_c)
    plot_logical_time(ax_d_pop, ax_d_er, spliced)
    population_handles = [
        Line2D([], [], color=color, marker="o", ms=2.5, lw=0.8,
               ls="none" if channel == "P_1" else "-", label=f"${channel}$")
        for channel, color in POP_COLORS.items()
    ]
    for ax in (axes_b[0.5], ax_d_pop):
        ax.legend(handles=population_handles, loc="lower center",
                  bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=6, frameon=False,
                  handlelength=1.3, handletextpad=0.4, columnspacing=1.1, borderaxespad=0)
    plot_correction_scan(ax_e, corr, corr_pc)
    plot_ssb_convergence(ax_f)
    x_max = _sequence_width(ssb_sequence())
    plot_sequence(ax_g, slerb_sequence(), "SLERB", x_max)
    plot_sequence(ax_h, ssb_sequence(), "SSB", x_max)
    plot_sequence_key(ax_g, x_max)

    for target, letter, x in ((axes_a["amp1"], "a", -0.36), (axes_b[0.5], "b", -0.17), (ax_c, "c", -0.38),
                              (ax_d_pop, "d", -0.19), (ax_e, "e", -0.36), (ax_f, "f", -0.17)):
        y = 1.0 if letter in "def" else (1.0 if letter != "b" else 1.25)
        add_panel_label(target, letter, x=x, y=y)
    for target, letter in ((ax_g, "g"), (ax_h, "h")):
        # level with the blocks, so each letter reads with its own strip
        y = (SEQ_BLOCK_TOP / 2 - SEQ_Y_RANGE[0]) / np.ptp(SEQ_Y_RANGE)
        add_panel_label(target, letter, x=-0.098, y=y, va="center_baseline")

    us = 1e6
    print(f"Loop {sched['pulse_time']*us:.3f} µs, ramp {sched['ramp_frac']}, det {sched['min_det']}–{sched['max_det']}; "
          f"RF π {sched['rf_start']*us:.2f}–{sched['rf_end']*us:.2f} µs, loop 2 at {sched['loop2_start']*us:.2f} µs")
    print(f"Joint qubit gate time {qubit_fit.gate_time*us:.3f} ± {qubit_fit.gate_time_err*us:.3f} µs "
          f"(reduced chi2 {qubit_fit.reduced_chi2:.2f}); shell phase offsets (rad): "
          + ", ".join(f"{m}: {p[0]-np.pi:+.3f}±{qubit_fit.shell_phi_err[m]:.3f}" for m, p in qubit_fit.shell_params.items()))
    for name, f in (("coarse", coarse), ("fine", fine), ("spliced", spliced)):
        print(f"Logical gate time {name}: {f.gate_time*us:.3f} ± {f.gate_time_err*us:.3f} µs, erasure at gate "
              f"{f.erasure_at_gate:.3f} ± {f.erasure_at_gate_err:.3f}, reduced chi2 {f.reduced_chi2:.2f}")
    print(f"J_z^2 correction optimum {corr.x0:.4f} ± {corr.x0_err:.4f} turns "
          f"({2*corr.x0:.4f} ± {2*corr.x0_err:.4f} π rad), minimum erasure "
          f"{corr.e_min:.3f} ± {corr.e_min_err:.3f}, sigma {corr.sigma:.4f}, reduced chi2 {corr.reduced_chi2:.2f}")

    if save:
        folder = Path(output_dir or (EXPORTS_DIR / "methods"))
        folder.mkdir(parents=True, exist_ok=True)
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            path = folder / f"fig_entangling_gate_implementation.{ext}"
            fig.savefig(path, **kw)
            print(f"Exported: {path}")
    return fig


if __name__ == "__main__":
    build_figure()
