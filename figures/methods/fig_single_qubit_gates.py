"""Methods figure: construction of the logical single-qubit Cliffords and single-ion recovery calibration.

Panels:
  (a) Compiled logical Hadamard (C17) as played in the fault-tolerant Clifford RB of the
      main text (RBQECOddRobust, RIDs 110712-110736): ``logical_gate_sequences_odd_robust.json``,
      variant "fast". RF pulses have sin^2 amplitude edges (ZeemanRF.ramp_program: 2 us edges;
      short pulses run at a reduced level 2^(-k/2)); J_z^2 pulses from Raman beam 1 with
      durations from the archived theta->time LUT; >= 4 us between RF pulses.
      Drawn in the main-text sequence style on the true time axis; RF pulses coloured by
      their axis phase on the panel (c) colour map.
  (b) Duration of all 24 Cliffords on the same hardware timeline, split into RF, J_z^2 and
      dead time, sorted; dashed line marks the mean.
  (c) U_ij of the Hadamard in the shell basis from the odd-light-shift model
      (measured J_z and J_z^3 terms of the J_z^2 pulses, scaled by the gate's laser power):
      square area ∝ |U_ij|, colour = arg U_ij (global phase fixed by U_00 of the logical
      block), cmasher ``emergency_s``.
  (d) Recovery sideband detuning scans for the E- and E+ branches (RIDs 110246, 110247).
  (e) Virtual-Z correction z_corr of the recovery light shift (RID 110251).
  (f) Relative optical phase between the two recovery branches (RID 110252).

Pulse table: data/inputs/rb_odd_robust_clifford_pulses.json (the pulse program the
RBQECOddRobust runs played). Hardware timing (RF pi time x
time factor, ramp time, J_z^2 LUT) comes from the archive of RID 110712.

The RB experiment operates in the decoded frame, where the codewords are the Zeeman
states |-5/2> and |+5/2> and the injected errors are J_x rotations; this frame is related
to the J_x-eigenstate convention of the text by a pi/2 rotation about J_y. Panel (c)
therefore labels the Zeeman pairs directly with the shell states.

Generates:
  - exports/methods/fig_single_qubit_gates.pdf
  - exports/methods/fig_single_qubit_gates.png
"""

from pathlib import Path
import json
import sys
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import h5py
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from scipy.linalg import expm
from scipy.optimize import curve_fit

from config import DATA_DIR, EXPORTS_DIR
from config.style import (
    COLORS,
    FULL_WIDTH,
    LOGICAL_STYLES,
    add_panel_label,
    apply_style,
    style_data_axes,
)
from src.analysis.single_qubit.rb_qec_calibrations import (
    analyze_branch_phase,
    analyze_recovery_refinement,
    analyze_z_corr,
    cosine_fringe_min,
    gaussian_peak,
)
from src.analysis.gate_sequence.pulse_timeline import jz2_pulse_time
from src.analysis.single_qubit.rb_qec import odd_light_shift
from src.data.loader import load_experiment

FIGURE_ID = "methods.fig_single_qubit_gates"

SEQUENCE_JSON = DATA_DIR / "inputs" / "rb_odd_robust_clifford_pulses.json"
SEQUENCE_VARIANT = "fast"  # RBQECOddRobust.ODD_ROBUST_VARIANT
RB_RID = 110712  # main-text fault-tolerant Clifford RB; hardware settings from its archive
EXAMPLE_CLIFFORD = "C17"  # logical Hadamard

# Hardware rules of rb_qec / ZeemanRF (ARTIQ experiment code)
RF_OFF_GAP_US = 4.0      # RF_OFF_GAP_S: minimum time from one RF pulse's end to the next start
RAMP_LEVELS = 8          # ZeemanRF amplitude levels 2^(-k/2), k = 0..7
JZ2_MIN_US = 0.1         # shorter J_z^2 commands are played as delays
# Odd-light-shift model for which the pulse table was designed: J_z and J_z^3 terms of a
# J_z^2 pulse at full laser power, per unit J_z^2 angle (``odd_light_shift``: the ``calibration``
# of data/inputs/ssb_clifford_pulses.json). They are part of the sequence definition, so they are
# not refitted here.
A1_MEASURED, A3_MEASURED = odd_light_shift()

CALIBRATION_RIDS = (110246, 110247, 110251, 110252)

# Colors
RF_COLOR = mcolors.to_hex(cmr.guppy(0.58))  # main-text RF purple
RAMAN1_COLOR = mcolors.to_hex(cmr.guppy(0.80))  # main-text Raman 1 blue (J_z^2 pulses)
JZ2_COLOR = RAMAN1_COLOR
RULE_COLOR = "#DCE1E5"
PULSE_LW = 1.0
PULSE_FILL_ALPHA = 0.19
PHASE_CMAP = cmr.emergency_s
GAP_COLOR = "#D5DAE0"
INK_COLOR = "#354353"
E_MINUS_COLOR = COLORS["blue"]
E_PLUS_COLOR = COLORS["vermillion"]
DATA_COLOR = COLORS["blue"]
SHELL_COLORS = (
    LOGICAL_STYLES["logical"]["color"],
    LOGICAL_STYLES["first_order"]["color"],
    LOGICAL_STYLES["second_order"]["color"],
)

M_VALUES = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
# Shell ordering in the decoded frame: (0, 1 | E1 0, E1 1 | E2 0, E2 1)
SHELL_ORDER = [0, 5, 1, 4, 2, 3]
SHELL_LABELS = [
    r"$\mathbb{0}$",
    r"$\mathbb{1}$",
    r"$\mathcal{E}_1\mathbb{0}$",
    r"$\mathcal{E}_1\mathbb{1}$",
    r"$\mathcal{E}_2\mathbb{0}$",
    r"$\mathcal{E}_2\mathbb{1}$",
]

DATA_MS = 3.0
DATA_CAP = 1.5
DATA_ELW = 0.7
FIT_LW = 1.1


# ---------------------------------------------------------------------------
# Pulse-table helpers
# ---------------------------------------------------------------------------
def _spin_operators() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    j = 2.5
    jp = np.zeros((6, 6), dtype=complex)
    for i, m in enumerate(M_VALUES[:-1]):
        jp[i + 1, i] = np.sqrt(j * (j + 1) - m * (m + 1))
    jx = 0.5 * (jp + jp.conj().T)
    jy = (jp - jp.conj().T) / 2j
    jz = np.diag(M_VALUES).astype(complex)
    return jx, jy, jz


def load_clifford_table(path: Path = SEQUENCE_JSON) -> Dict[str, dict]:
    """Return the 24 Clifford entries (variant ``fast``) keyed C00..C23."""
    with open(path, encoding="utf-8") as handle:
        gates = json.load(handle)["gates"]
    return {f"C{i:02d}": gates[f"C{i:02d}"][SEQUENCE_VARIANT] for i in range(24)}


def hardware_settings(rid: int = RB_RID) -> Dict[str, object]:
    """RF pi time, ramp time and J_z^2 LUT that ``rb_qec`` used for run ``rid``."""
    run = load_experiment(rid, figure_id=FIGURE_ID)
    with h5py.File(run.file_path, "r") as f:
        a = f["archive"]
        pi = float(a["lines.Zeeman_D52.pi_time"][()])
        factor = float(a["clifford_qec.rf.time_factor"][()])
        scale = float(a["clifford_qec.rf.scale"][()])
        n = int(a["lines.raman0.interpolations.jz2.n_pulses"][()])
        out = dict(
            rf_pi_us=pi * factor / scale * 1e6,
            ramp_us=float(a["rf.phaser.ramp_time"][()]) * 1e6 if bool(a["clifford_qec.rf.ramp"][()]) else 0.0,
            jz2_theta=np.asarray(a["lines.raman0.interpolations.jz2.theta"][()]) / n,
            jz2_time_us=np.asarray(a["lines.raman0.interpolations.jz2.time"][()]) * 1e6,
        )
    return out


def rf_ramp_program(area_us: float, ramp_us: float) -> Tuple[float, float]:
    """ZeemanRF.ramp_program: (amplitude level, hold) of a sin^2-edged pulse of this area."""
    for k in range(RAMP_LEVELS):
        a = 2.0 ** (-k / 2)
        if a * ramp_us <= area_us:
            return a, area_us / a - ramp_us
    return 2.0 ** (-(RAMP_LEVELS - 1) / 2), 0.0


def sequence_unitary(ops: List[dict], power: float = 1.0) -> np.ndarray:
    """Unitary of a pulse list in the odd-light-shift model (Zeeman basis).

    RF: exp(-i a (cos 2πφ Jx + sin 2πφ Jy)); JZ2: exp(-i a h) with h = -Jz²/2 + A1 Jz + A3 Jz³
    (A1, A3 rescaled with the laser power at fixed A1 + 8.25 A3); VIRTUAL_Z: exp(-i a Jz).
    This is the model the sequences were optimized in.
    """
    jx, jy, jz = _spin_operators()
    vector = A1_MEASURED + 8.25 * A3_MEASURED
    a3 = power * A3_MEASURED
    a1 = vector - 8.25 * a3
    h = -(jz @ jz) / 2.0 + a1 * jz + a3 * (jz @ jz @ jz)
    u = np.eye(6, dtype=complex)
    for op in ops:
        a = float(op["angle_rad"])
        ph = 2 * np.pi * float(op["phase_turns"])
        gen = {"RF": np.cos(ph) * jx + np.sin(ph) * jy, "JZ2": h, "VIRTUAL_Z": jz}[op["pulse_type"]]
        u = expm(-1j * a * gen) @ u
    return u


def sequence_timeline(ops: List[dict], hw: Dict[str, object]) -> Tuple[float, List[dict]]:
    """Segments (µs) as rb_qec plays them: ramped RF, LUT J_z^2, >= 4 µs between RF pulses."""
    t, last_rf_end = 0.0, -np.inf
    segs: List[dict] = []
    for op in ops:
        a = float(op["angle_rad"])
        kind = op["pulse_type"]
        if kind == "RF":
            t = max(t, last_rf_end + RF_OFF_GAP_US)
            phase = float(op["phase_turns"]) + (0.5 if a < 0 else 0.0)
            area = abs(a) / np.pi * hw["rf_pi_us"]
            if hw["ramp_us"] > 0:
                level, hold = rf_ramp_program(area, hw["ramp_us"])
                dur = hold + 2 * hw["ramp_us"]
            else:
                level, hold, dur = 1.0, area, area
            segs.append(dict(kind="RF", start=t, dur=dur, level=level, hold=hold,
                             ramp=hw["ramp_us"], angle=a, phase=phase % 1.0))
            t += dur
            last_rf_end = t
        elif kind == "JZ2":
            dur = jz2_pulse_time(a, hw["jz2_theta"], hw["jz2_time_us"])
            if dur > JZ2_MIN_US:
                segs.append(dict(kind="JZ2", start=t, dur=dur, angle=a))
            t += dur
        else:
            segs.append(dict(kind="VZ", start=t, dur=0.0, angle=a))
    return t, segs


def clifford_summary(table: Dict[str, dict], hw: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Durations, pulse counts and block-structure checks over the 24 Cliffords."""
    names, total, rf_t, jz_t, n_pulses = [], [], [], [], []
    max_off_block = 0.0
    mask = np.ones((6, 6), dtype=bool)
    for k in range(3):
        mask[2 * k:2 * k + 2, 2 * k:2 * k + 2] = False
    for key, entry in table.items():
        ops = entry["pulse_operations"]
        t_tot, segs = sequence_timeline(ops, hw)
        names.append(entry["name"])
        total.append(t_tot)
        rf_t.append(sum(s["dur"] for s in segs if s["kind"] == "RF"))
        jz_t.append(sum(s["dur"] for s in segs if s["kind"] == "JZ2"))
        n_pulses.append(sum(1 for s in segs if s["kind"] in ("RF", "JZ2")))
        u = sequence_unitary(ops, entry["power_scale"])[np.ix_(SHELL_ORDER, SHELL_ORDER)]
        max_off_block = max(max_off_block, float(np.abs(u[mask]).max()))
    total, rf_t, jz_t = np.array(total), np.array(rf_t), np.array(jz_t)
    return dict(
        keys=np.array(list(table.keys())),
        names=np.array(names),
        total_us=total,
        rf_us=rf_t,
        jz2_us=jz_t,
        gap_us=total - rf_t - jz_t,
        n_pulses=np.array(n_pulses),
        max_off_block=max_off_block,
    )


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _rf_envelope(seg: dict, n: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """Time (µs) and amplitude of a sin^2-edged RF pulse."""
    r, hold, lev = seg["ramp"], seg["hold"], seg["level"]
    if r <= 0:
        return np.array([0, 0, seg["dur"], seg["dur"]]) + seg["start"], np.array([0, lev, lev, 0])
    up = np.linspace(0, r, n)
    t = np.r_[up, r + hold + up]
    y = lev * np.r_[np.sin(0.5 * np.pi * up / r) ** 2, np.cos(0.5 * np.pi * up / r) ** 2]
    return seg["start"] + t, y


def _rf_axis_angle(phase_turns: float) -> float:
    """RF rotation-axis angle φ in (-π, π] for the axis cos φ J_x + sin φ J_y."""
    return 2 * np.pi * (((phase_turns + 0.5) % 1.0) - 0.5)


def plot_pulse_sequence(ax: plt.Axes, entry: dict, hw: Dict[str, object]) -> None:
    """Panel (a): the compiled logical Hadamard as played (ramped RF, J_z^2) versus time.

    Drawn in the style of the main-text RB sequence (outlined pulses with a light fill on
    thin lane rules) but on the true time axis. RF pulses are coloured by their rotation-axis
    phase φ on the same cyclic map as panel (c); J_z^2 pulses use the Raman 1 colour.
    """
    t_tot, segs = sequence_timeline(entry["pulse_operations"], hw)
    lanes = {"RF": 1.0, "Raman 1": 0.0}
    h = 0.7
    x_end = t_tot + 3
    norm = mcolors.Normalize(-np.pi, np.pi)
    for lane_y in lanes.values():
        ax.hlines(lane_y, 0.0, x_end, color=RULE_COLOR, lw=0.6, zorder=1)
    for s in segs:
        if s["kind"] == "RF":
            col = PHASE_CMAP(norm(_rf_axis_angle(s["phase"])))
            t, y = _rf_envelope(s)
            top = lanes["RF"] + h * y
            ax.fill_between(t, lanes["RF"], top, color=col, alpha=PULSE_FILL_ALPHA, lw=0, zorder=2)
            ax.plot(t, top, color=col, lw=PULSE_LW, solid_capstyle="round", zorder=3)
        elif s["kind"] == "JZ2":
            y0, t0, w = lanes["Raman 1"], s["start"], s["dur"]
            hb = 0.88 * h
            ax.fill_between([t0, t0 + w], y0, y0 + hb, color=RAMAN1_COLOR,
                            alpha=PULSE_FILL_ALPHA, lw=0, zorder=2)
            ax.plot([t0, t0, t0 + w, t0 + w], [y0, y0 + hb, y0 + hb, y0], color=RAMAN1_COLOR,
                    lw=PULSE_LW, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    ax.set_xlim(-2, x_end)
    ax.set_ylim(-0.25, 2.25)
    ax.set_yticks([lanes["RF"] + h / 2, lanes["Raman 1"] + 0.44 * h])
    ax.set_yticklabels(["RF", "Raman 1"], fontsize=6.5, color=INK_COLOR)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("Time (µs)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_position(("data", -0.2))
    ax.tick_params(axis="x", top=False, direction="out")

    # RF phase key: same cyclic map and range as panel (c)
    cax = ax.inset_axes([0.70, 0.95, 0.28, 0.045])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=PHASE_CMAP), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cb.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(length=1.5, width=0.5, labelsize=5.5, pad=1)
    cb.ax.xaxis.set_ticks_position("bottom")
    cax.text(-0.03, 0.5, r"RF phase $\varphi$", transform=cax.transAxes, ha="right",
             va="center", fontsize=6.0, color=INK_COLOR)


def plot_clifford_durations(ax: plt.Axes, summary: Dict[str, np.ndarray]) -> None:
    """Panel (b): duration of each compiled Clifford, split by control."""
    order = np.argsort(summary["total_us"], kind="stable")
    x = np.arange(len(order))
    rf = summary["rf_us"][order]
    jz = summary["jz2_us"][order]
    gap = summary["gap_us"][order]
    w = 0.78
    ax.bar(x, rf, w, color=RF_COLOR, edgecolor="none", label="RF", zorder=2)
    ax.bar(x, jz, w, bottom=rf, color=JZ2_COLOR, edgecolor="none",
           label=r"$\hat J_z^2$", zorder=2)
    ax.bar(x, gap, w, bottom=rf + jz, color=GAP_COLOR, edgecolor="none",
           label="Dead time", zorder=2)
    mean = float(np.mean(summary["total_us"]))
    ax.axhline(mean, color=INK_COLOR, lw=0.7, ls="--", zorder=3)
    ax.text(0.2, mean + 3, "Mean", fontsize=5.5, color=INK_COLOR, ha="left", va="bottom")

    # Mark the Hadamard shown in (a)
    idx = int(np.where(summary["keys"][order] == EXAMPLE_CLIFFORD)[0][0])
    ax.annotate("H", (x[idx], summary["total_us"][order][idx] + 2), xytext=(0, 5),
                textcoords="offset points", ha="center", va="bottom", fontsize=5.5,
                color=INK_COLOR,
                arrowprops=dict(arrowstyle="-|>", color=INK_COLOR, lw=0.5,
                                mutation_scale=4, shrinkA=0, shrinkB=0))

    ax.set_xlim(-0.8, len(order) - 0.2)
    ax.set_ylim(0, 150)
    ax.set_xticks([0, 5, 10, 15, 20, 23])
    ax.set_xticklabels(["1", "6", "11", "16", "21", "24"])
    ax.set_xlabel("Clifford (sorted)")
    ax.set_ylabel("Duration (µs)")
    style_data_axes(ax)
    ax.tick_params(axis="x", which="both", top=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.1)


def plot_phase_matrix(ax: plt.Axes, cax: plt.Axes, entry: dict) -> None:
    """Panel (c): U in the shell basis; square area ∝ |U_ij|, colour = arg U_ij."""
    u = sequence_unitary(entry["pulse_operations"], entry["power_scale"])
    u = u[np.ix_(SHELL_ORDER, SHELL_ORDER)]
    u = u * np.exp(-1j * np.angle(u[0, 0]))  # global phase: U_00 of the logical block real
    norm = mcolors.Normalize(-np.pi, np.pi)
    ax.set_facecolor("#ECEFF2")
    for i in range(6):
        for j in range(6):
            mag = abs(u[i, j])
            if mag < 1e-3:
                continue
            side = np.sqrt(mag / np.abs(u).max()) * 0.92
            ax.add_patch(patches.Rectangle((j - side / 2, i - side / 2), side, side,
                                           facecolor=PHASE_CMAP(norm(np.angle(u[i, j]))),
                                           edgecolor=INK_COLOR, linewidth=0.35, zorder=3))
    for k, col in enumerate(SHELL_COLORS):
        ax.add_patch(patches.Rectangle((2 * k - 0.5, 2 * k - 0.5), 2, 2, fill=False,
                                       edgecolor=col, linewidth=1.2, zorder=4))
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(5.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(SHELL_LABELS, fontsize=5.5)
    ax.set_yticklabels(SHELL_LABELS, fontsize=5.5)
    ax.tick_params(length=0, pad=1.5, top=False, right=False)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color("#8C96A1")
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=PHASE_CMAP), cax=cax)
    cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cb.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(length=1.5, width=0.5, labelsize=5.5, pad=1)
    cb.set_label(r"$\arg U_{ij}$ (rad)", labelpad=1)


def _errorbar(ax, x, y, yerr, color, marker="o", label=None):
    ax.errorbar(x, y, yerr=yerr, fmt=marker, color=color, markerfacecolor=color,
                markeredgecolor=color, markersize=DATA_MS, capsize=DATA_CAP,
                elinewidth=DATA_ELW, label=label, zorder=3)


def plot_recovery_detuning(ax: plt.Axes, recovery) -> Dict[str, Tuple[float, float]]:
    """Panel (d): E- and E+ recovery sideband detuning scans with Gaussian fits."""
    centers = {}
    grid = np.linspace(-7.2, 7.2, 300)
    for branch, color, marker, label in (
        (recovery.e_minus, E_MINUS_COLOR, "o", r"$E^-$"),
        (recovery.e_plus, E_PLUS_COLOR, "s", r"$E^+$"),
    ):
        x = branch.detuning_hz * 1e-3 - branch.nominal_center_khz
        y = branch.detuning_transfer
        ye = branch.detuning_transfer_err
        popt, pcov = curve_fit(gaussian_peak, x, y, p0=[0.0, 5.0, 0.8, 0.1], sigma=ye,
                               absolute_sigma=True, maxfev=20000)
        chi2r = float(np.sum(((y - gaussian_peak(x, *popt)) / ye) ** 2)) / max(len(x) - 4, 1)
        perr = np.sqrt(np.diag(pcov) * max(1.0, chi2r))  # inflate for reduced chi^2 > 1
        centers[branch.branch] = (branch.nominal_center_khz + popt[0], perr[0])
        ax.plot(grid, np.clip(gaussian_peak(grid, *popt), 0, 1), color=color, lw=FIT_LW, zorder=2)
        _errorbar(ax, x, y, ye, color, marker, label)
    ax.set_xlim(-6.8, 6.8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Detuning from set point (kHz)")
    ax.set_ylabel("Transfer probability")
    style_data_axes(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=1.2, columnspacing=1.2, borderaxespad=0.1)
    return centers


def plot_fringe(ax: plt.Axes, x: np.ndarray, res, x_opt: float, xlabel: str) -> None:
    """Panels (e, f): error versus a recovery phase parameter with a cosine fit."""
    _errorbar(ax, x, res.error, res.error_err, DATA_COLOR)
    grid = np.linspace(-0.1, 1.05, 300)
    fit = cosine_fringe_min(grid, res.offset, res.contrast, x_opt)
    ax.plot(grid, np.clip(fit, 0, 1), color=DATA_COLOR, lw=FIT_LW, zorder=2)
    ax.set_xlim(-0.04, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Error")
    style_data_axes(ax)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def build_figure(save: bool = True, output_dir: Optional[Path] = None) -> plt.Figure:
    """Build and export the single-qubit gate Methods figure."""
    apply_style()

    table = load_clifford_table()
    hw = hardware_settings()
    summary = clifford_summary(table, hw)
    example = table[EXAMPLE_CLIFFORD]

    for rid in CALIBRATION_RIDS:
        load_experiment(rid, figure_id=FIGURE_ID,
                        notes="Single-ion recovery calibration for logical Clifford RB")
    recovery = analyze_recovery_refinement(110246, 110247, 110248, 110249)
    z_corr = analyze_z_corr(110251)
    branch = analyze_branch_phase(110252)

    fig = plt.figure(figsize=(FULL_WIDTH, 4.15))

    # Row 1: (a) pulse sequence, (b) Clifford durations
    ax_a = fig.add_axes([0.075, 0.635, 0.555, 0.27])
    ax_b = fig.add_axes([0.715, 0.635, 0.27, 0.27])

    # Row 2: (c) shell-basis unitary, (d) detuning, (e) z_corr, (f) branch phase
    mat_w = 0.20
    mat_h = mat_w * FULL_WIDTH / 4.15
    ax_c = fig.add_axes([0.06, 0.1, mat_w, mat_h])
    cax = fig.add_axes([0.275, 0.1, 0.009, mat_h])
    # Equal widths and equal gaps; each gap leaves room for the next panel's y labels.
    row2_w, row2_step = 0.14, 0.205
    row2_left = [0.43 + i * row2_step for i in range(3)]
    ax_d, ax_e, ax_f = (fig.add_axes([x, 0.12, row2_w, 0.33]) for x in row2_left)

    plot_pulse_sequence(ax_a, example, hw)
    plot_clifford_durations(ax_b, summary)
    plot_phase_matrix(ax_c, cax, example)
    centers = plot_recovery_detuning(ax_d, recovery)
    plot_fringe(ax_e, z_corr.z_corr_turns, z_corr, z_corr.optimal_z_corr,
                r"Correction $z_\mathrm{corr}$ (turns)")
    plot_fringe(ax_f, branch.branch_phase_turns, branch, branch.optimal_branch_phase,
                r"Phase $\Delta\phi_\mathrm{branch}$ (turns)")
    ax_e.set_ylim(0, 0.8)
    ax_f.set_ylim(0, 0.4)

    y_top = 0.965
    add_panel_label(fig, "a", x=0.012, y=y_top)
    add_panel_label(fig, "b", x=0.655, y=y_top)
    y_bot = 0.475
    add_panel_label(fig, "c", x=0.012, y=y_bot)
    for letter, x in zip("def", row2_left):
        add_panel_label(fig, letter, x=x - 0.06, y=y_bot)

    fig._methods_summary = dict(  # for reporting / tests
        mean_duration_us=float(np.mean(summary["total_us"])),
        mean_pulses=float(np.mean(summary["n_pulses"])),
        max_off_block=summary["max_off_block"],
        rf_pi_us=hw["rf_pi_us"],
        recovery_centers_khz=centers,
        z_corr_turns=(z_corr.optimal_z_corr, z_corr.optimal_z_corr_err),
        branch_phase_turns=(branch.optimal_branch_phase, branch.optimal_branch_phase_err),
    )

    if save:
        folder = Path(output_dir or (EXPORTS_DIR / "methods"))
        folder.mkdir(parents=True, exist_ok=True)
        pdf_path = folder / "fig_single_qubit_gates.pdf"
        png_path = folder / "fig_single_qubit_gates.png"
        fig.savefig(pdf_path)
        fig.savefig(png_path, dpi=300)
        print(f"Exported: {pdf_path}")
        print(f"Exported: {png_path}")
        for key, val in fig._methods_summary.items():
            print(f"  {key}: {val}")

    return fig


if __name__ == "__main__":
    build_figure()
