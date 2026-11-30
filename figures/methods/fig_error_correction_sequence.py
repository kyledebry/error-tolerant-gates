"""Methods figure: Two-ion error correction sequence, calibration, and error overhead.

Multi-panel structure:
  (a) Trap mode participation: axial harmonic potential with Ion 1 and Ion 2,
      showing normal-mode displacement vectors for COM (+1, +1) and Stretch (+1, -1).
  (b) Normal mode vector decomposition: participation vectors for Ion 1 and Ion 2
      projected onto the orthogonal COM and Stretch mode axes.
  (c) QEC energy level diagram: D5/2 Zeeman manifold with code states |0⟩, |1⟩,
      first-order errors |E1 0⟩, |E1 1⟩, and second-order errors |E2 0⟩, |E2 1⟩,
      showing the two-tone Raman recovery transitions addressing both COM and Stretch
      motional sidebands.
  (d) Sideband frequency calibration: Raman recovery line spectroscopy for COM and
      Stretch modes across detunings from prediction, with trials deduplicated and combined.
  (e) Relative arm phase calibration: parity contrast modulation vs. branch phase
      ϕ_branch, showing initial and tracking calibrations.
  (f) Motional mode thermometry: sideband cooling thermometry flops for COM and
      Stretch blue and red sidebands, with legend horizontally laid out above the panel.
  (g) Error overhead on error-free states: direct comparison of parity oscillations
      on unperturbed (inject = 0) states with recovery off vs. recovery on.

Generates:
  - exports/methods/fig_error_correction_sequence.pdf
  - exports/methods/fig_error_correction_sequence.png
"""

from pathlib import Path
import sys
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import matplotlib.colors as mcolors
import matplotlib.patches as patches
from matplotlib.patches import Circle, FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from config import EXPORTS_DIR
from config.style import (
    COLORS,
    FULL_WIDTH,
    apply_style,
    add_panel_label,
    style_data_axes,
    LOGICAL_STYLES,
)
from src.data.loader import load_experiment

FIGURE_ID = "methods.fig_error_correction_sequence"

# Style palette matching main text conventions
ION1_COLOR = "#3178B7"
ION2_COLOR = "#D18145"
COM_COLOR = "#8066AF"
STR_COLOR = "#279C90"
INK_COLOR = "#354353"
AXIS_COLOR = "#A4AEB9"
COLOR_CODE = COLORS["blue"]
COLOR_REC_OFF = COLORS["blue"]
COLOR_REC_ON = COLORS["vermillion"]
COLOR_ERR1 = LOGICAL_STYLES["first_order"]["color"]
COLOR_ERR2 = LOGICAL_STYLES["second_order"]["color"]
COLOR_SPEC = "#B0B8C0"
BEAM1_COLOR = "#2C3E50"

# Calibration RIDs
SPECTRA_COM_RIDS = (109371, 109367)
SPECTRA_STR_RIDS = (109373, 109369)
BRANCH_PHASE_CAL_RID = 112769
THERMOMETRY_COM_RID = 106521
THERMOMETRY_STR_RID = 106522
HEALTHY_OVERHEAD_RID = 112930


def _arrow(
    ax: plt.Axes,
    a: Tuple[float, float],
    b: Tuple[float, float],
    color: str,
    lw: float = 1.6,
    dashed: bool = False,
    zorder: int = 3,
    scale: float = 11.0,
    end_gap: float = 0.0,
) -> None:
    """Draw a styled arrow between two points."""
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=scale,
            color=color,
            linewidth=lw,
            linestyle=(0, (4, 3)) if dashed else "-",
            zorder=zorder,
            shrinkA=0,
            shrinkB=end_gap,
        )
    )


def plot_trap_mode_participation(ax: plt.Axes) -> None:
    """Panel (a): Trap potential and axial normal mode participation."""
    ax.set(xlim=(-2.05, 2.05), ylim=(-0.65, 2.85), aspect="equal")
    ax.axis("off")

    x = np.linspace(-1.58, 1.58, 600)
    potential = 1.10 + 0.65 * x * x
    ax.plot(x, potential, color="#8392A3", lw=1.8, solid_capstyle="round", zorder=1)

    radius = 0.155
    ion_y = 1.10 + 0.65 * 0.8**2 + radius
    for ion_x, col, name in ((-0.8, ION1_COLOR, "Ion 1"), (0.8, ION2_COLOR, "Ion 2")):
        ax.add_patch(
            Circle(
                (ion_x, ion_y),
                radius,
                facecolor=col,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        )
        ax.add_patch(
            Circle(
                (ion_x - 0.045, ion_y + 0.05),
                0.035,
                facecolor="white",
                edgecolor="none",
                alpha=0.58,
                zorder=4,
            )
        )
        ax.text(
            ion_x,
            ion_y + radius + 0.14,
            name,
            color=col,
            fontsize=6.0,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    for row_y, col, directions, coefficients, mode_name in (
        (0.52, COM_COLOR, (1, 1), ("+1", "+1"), "COM"),
        (-0.16, STR_COLOR, (1, -1), ("+1", "−1"), "Stretch"),
    ):
        for ion_x, direction in zip((-0.8, 0.8), directions):
            _arrow(
                ax,
                (ion_x - direction * 0.28, row_y),
                (ion_x + direction * 0.28, row_y),
                col,
                lw=1.6,
                scale=9,
            )
        for label_x, label, align in (
            (-1.28, coefficients[0], "right"),
            (1.28, coefficients[1], "left"),
        ):
            ax.text(
                label_x,
                row_y,
                label,
                color=col,
                fontsize=6.5,
                fontweight="bold",
                va="center",
                ha=align,
            )
        ax.text(
            0.0,
            row_y + 0.16,
            mode_name,
            color=col,
            fontsize=6.0,
            fontweight="bold",
            va="center",
            ha="center",
        )


def plot_participation_vectors(ax: plt.Axes) -> None:
    """Panel (b): Normal mode vector decomposition in the COM-Stretch basis."""
    ax.set(xlim=(-0.40, 1.30), ylim=(-1.08, 1.18), aspect="equal")
    ax.axis("off")

    _arrow(ax, (-0.28, 0.0), (1.04, 0.0), AXIS_COLOR, lw=1.0, scale=8.0, zorder=0)
    _arrow(ax, (0.0, -0.98), (0.0, 1.04), AXIS_COLOR, lw=1.0, scale=8.0, zorder=0)

    ax.text(1.08, 0.0, "COM", color=INK_COLOR, fontsize=6.5, ha="left", va="center")
    ax.text(
        0.0, 1.09, "Stretch", color=INK_COLOR, fontsize=6.5, ha="center", va="bottom"
    )

    h = 1.0 / np.sqrt(2.0)
    directions = ((1, 1, ION1_COLOR, "Ion 1"), (1, -1, ION2_COLOR, "Ion 2"))
    for i, (sx, sy, col, label) in enumerate(directions):
        origin = np.array([0.025, 0.055 if i == 0 else -0.055])
        elbow = origin + np.array([sx * h, 0.0])
        tip = origin + np.array([sx * h, sy * h])

        _arrow(
            ax,
            tuple(origin),
            tuple(elbow),
            col,
            lw=1.2,
            dashed=False,
            scale=9.0,
            zorder=2,
        )
        _arrow(
            ax,
            tuple(elbow),
            tuple(tip),
            col,
            lw=1.2,
            dashed=False,
            scale=8.0,
            zorder=2,
            end_gap=8.0,
        )
        _arrow(ax, tuple(origin), tuple(tip), col, lw=1.8, scale=10.0, zorder=5)

        ax.plot(*origin, "o", color=col, markersize=3.0, zorder=7)
        ax.text(
            tip[0] + sx * 0.06,
            tip[1] + sy * 0.03,
            label,
            color=col,
            fontsize=6.5,
            fontweight="bold",
            ha="left" if sx > 0 else "right",
            va="bottom" if sy > 0 else "top",
        )


def plot_energy_level_panel(ax: plt.Axes) -> None:
    r"""Panel (c): QEC Energy Level Diagram with blackboard bold and \mathcal{E} kets."""
    ax.axis("off")
    ax.set_xlim(-3.15, 3.15)
    ax.set_ylim(-0.75, 2.35)

    rf_purple = mcolors.to_hex(cmr.guppy(0.58))
    m_vals = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    delta_y = 0.13
    delta_mot_com = 0.10
    delta_mot_str = 0.20

    # D5/2 Zeeman levels
    for m in m_vals:
        y = m * delta_y
        is_code = abs(m) == 2.5
        is_err1 = abs(m) == 1.5
        is_err2 = abs(m) == 0.5

        if is_code:
            col, lw = COLOR_CODE, 2.0
        elif is_err1:
            col, lw = COLOR_ERR1, 1.6
        elif is_err2:
            col, lw = COLOR_ERR2, 1.6
        else:
            col, lw = COLOR_SPEC, 1.0

        ax.plot([m - 0.32, m + 0.32], [y, y], color=col, lw=lw, zorder=2)

    # Motional sideband states above code states (COM and Stretch)
    for m in [-2.5, 2.5]:
        y_c = m * delta_y + delta_mot_com
        y_s = m * delta_y + delta_mot_str
        ax.plot(
            [m - 0.30, m + 0.30], [y_c, y_c], ":", color=COM_COLOR, lw=1.2, zorder=2
        )
        ax.plot(
            [m - 0.30, m + 0.30], [y_s, y_s], ":", color=STR_COLOR, lw=1.2, zorder=2
        )

    # State labels matching main text conventions
    ax.text(
        -2.5,
        -2.5 * delta_y - 0.08,
        r"$|\mathbb{0}\rangle$",
        ha="center",
        va="top",
        fontsize=8.5,
        color=COLOR_CODE,
        fontweight="bold",
    )
    ax.text(
        2.5,
        2.5 * delta_y - 0.08,
        r"$|\mathbb{1}\rangle$",
        ha="center",
        va="top",
        fontsize=8.5,
        color=COLOR_CODE,
        fontweight="bold",
    )

    ax.text(
        -1.5,
        -1.5 * delta_y - 0.08,
        r"$|\mathcal{E}_1 \mathbb{0}\rangle$",
        ha="center",
        va="top",
        fontsize=7.8,
        color=COLOR_ERR1,
        fontweight="bold",
    )
    ax.text(
        1.5,
        1.5 * delta_y - 0.08,
        r"$|\mathcal{E}_1 \mathbb{1}\rangle$",
        ha="center",
        va="top",
        fontsize=7.8,
        color=COLOR_ERR1,
        fontweight="bold",
    )

    ax.text(
        -0.5,
        -0.5 * delta_y - 0.08,
        r"$|\mathcal{E}_2 \mathbb{0}\rangle$",
        ha="center",
        va="top",
        fontsize=7.8,
        color=COLOR_ERR2,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.5 * delta_y - 0.08,
        r"$|\mathcal{E}_2 \mathbb{1}\rangle$",
        ha="center",
        va="top",
        fontsize=7.8,
        color=COLOR_ERR2,
        fontweight="bold",
    )

    # Manifold label
    ax.text(
        -2.85,
        0.0,
        r"$D_{5/2}$",
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#283541",
    )

    # P3/2 manifold
    y_p32 = 2.10
    for m in (-1.5, -0.5, 0.5, 1.5):
        y_p = y_p32 + m * 0.06
        ax.plot([m - 0.30, m + 0.30], [y_p, y_p], color="#444444", lw=1.4, zorder=2)
    ax.text(
        -2.0,
        y_p32 - 0.04,
        r"$P_{3/2}$",
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#283541",
    )

    # Virtual intermediate levels
    y_virt_m = 1.62
    y_virt_p = 1.78
    ax.plot(
        [-1.85, -1.15], [y_virt_m, y_virt_m], "--", color="#888888", lw=1.0, zorder=1
    )
    ax.plot([1.15, 1.85], [y_virt_p, y_virt_p], "--", color="#888888", lw=1.0, zorder=1)

    # Swap RF arcs: E1 -> E2 (-1.5 -> -0.5 and +1.5 -> +0.5)
    arrow_swap_m = patches.FancyArrowPatch(
        (-1.5, -1.5 * delta_y + 0.03),
        (-0.6, -0.5 * delta_y + 0.03),
        connectionstyle="arc3,rad=-0.85",
        arrowstyle="-|>",
        mutation_scale=7.5,
        color=rf_purple,
        lw=1.1,
        zorder=4,
    )
    ax.add_patch(arrow_swap_m)

    arrow_swap_p = patches.FancyArrowPatch(
        (1.5, 1.5 * delta_y + 0.03),
        (0.6, 0.5 * delta_y + 0.03),
        connectionstyle="arc3,rad=0.85",
        arrowstyle="-|>",
        mutation_scale=7.5,
        color=rf_purple,
        lw=1.1,
        zorder=4,
    )
    ax.add_patch(arrow_swap_p)

    # Down branch (E2 0 -> 0):
    ax.annotate(
        "",
        xy=(-1.5, y_virt_m),
        xytext=(-0.5, -0.5 * delta_y + 0.02),
        arrowprops=dict(
            arrowstyle="->", color=BEAM1_COLOR, lw=1.1, shrinkA=1, shrinkB=0
        ),
    )
    ax.annotate(
        "",
        xy=(-2.40, -2.5 * delta_y + delta_mot_com),
        xytext=(-1.53, y_virt_m),
        arrowprops=dict(arrowstyle="->", color=COM_COLOR, lw=1.2, shrinkA=0, shrinkB=1),
    )
    ax.annotate(
        "",
        xy=(-2.60, -2.5 * delta_y + delta_mot_str),
        xytext=(-1.53, y_virt_m),
        arrowprops=dict(arrowstyle="->", color=STR_COLOR, lw=1.2, shrinkA=0, shrinkB=1),
    )

    # Up branch (E2 1 -> 1):
    ax.annotate(
        "",
        xy=(1.5, y_virt_p),
        xytext=(0.5, 0.5 * delta_y + 0.02),
        arrowprops=dict(
            arrowstyle="->", color=BEAM1_COLOR, lw=1.1, shrinkA=1, shrinkB=0
        ),
    )
    ax.annotate(
        "",
        xy=(2.40, 2.5 * delta_y + delta_mot_com),
        xytext=(1.53, y_virt_p),
        arrowprops=dict(arrowstyle="->", color=COM_COLOR, lw=1.2, shrinkA=0, shrinkB=1),
    )
    ax.annotate(
        "",
        xy=(2.60, 2.5 * delta_y + delta_mot_str),
        xytext=(1.53, y_virt_p),
        arrowprops=dict(arrowstyle="->", color=STR_COLOR, lw=1.2, shrinkA=0, shrinkB=1),
    )


def plot_frequency_calibration(ax: plt.Axes) -> None:
    """Panel (d): Raman recovery sideband spectra with combined binomial statistics."""

    def get_spectrum_combined(
        rids: Tuple[int, ...],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs_all, ys_all, ns_all = [], [], []
        for rid in rids:
            r = load_experiment(rid, figure_id=FIGURE_ID)
            x = np.round(r.axes["axis_0"] / 1e3, 3)
            y = r.channels["P_m12"]
            n = r.params.get("trials", 100)
            xs_all.extend(x)
            ys_all.extend(y)
            ns_all.extend([n] * len(x))

        xs_all = np.array(xs_all)
        ys_all = np.array(ys_all)
        ns_all = np.array(ns_all)

        u_xs = np.unique(xs_all)
        comb_y, comb_ye = [], []
        for ux in u_xs:
            mask = np.isclose(xs_all, ux, atol=1e-3)
            n_tot = np.sum(ns_all[mask])
            k_tot = np.sum(ys_all[mask] * ns_all[mask])
            p = k_tot / n_tot
            se = np.sqrt(max(p * (1.0 - p), 0.01) / n_tot)
            comb_y.append(p)
            comb_ye.append(se)

        order = np.argsort(u_xs)
        return u_xs[order], np.array(comb_y)[order], np.array(comb_ye)[order]

    xc, yc, yec = get_spectrum_combined(SPECTRA_COM_RIDS)
    xs, ys, yes = get_spectrum_combined(SPECTRA_STR_RIDS)

    def gauss(x, a, x0, s, c):
        return a * np.exp(-0.5 * ((x - x0) / s) ** 2) + c

    popt_c, _ = curve_fit(gauss, xc, yc, p0=[0.8, -30, 10, 0.02])
    popt_s, _ = curve_fit(gauss, xs, ys, p0=[0.8, -15, 10, 0.02])

    grid_x = np.linspace(-65, 5, 200)

    # Plot COM
    ax.plot(grid_x, gauss(grid_x, *popt_c), color=COM_COLOR, lw=1.2, zorder=2)
    m_c = (xc >= -65) & (xc <= 5)
    ax.errorbar(
        xc[m_c],
        yc[m_c],
        yerr=yec[m_c],
        fmt="o",
        color=COM_COLOR,
        markerfacecolor=COM_COLOR,
        markeredgecolor=COM_COLOR,
        markersize=3.2,
        capsize=1.5,
        elinewidth=0.7,
        label="COM",
        zorder=3,
    )

    # Plot Stretch
    ax.plot(grid_x, gauss(grid_x, *popt_s), color=STR_COLOR, lw=1.2, zorder=2)
    m_s = (xs >= -65) & (xs <= 5)
    ax.errorbar(
        xs[m_s],
        ys[m_s],
        yerr=yes[m_s],
        fmt="s",
        color=STR_COLOR,
        markerfacecolor=STR_COLOR,
        markeredgecolor=STR_COLOR,
        markersize=3.2,
        capsize=1.5,
        elinewidth=0.7,
        label="Stretch",
        zorder=3,
    )

    ax.set_xlabel("Detuning from prediction (kHz)")
    ax.set_ylabel("Transfer probability")
    ax.set_xlim(-62, 2)
    ax.set_xticks([-60, -40, -20, 0])
    ax.set_ylim(-0.04, 1.04)
    style_data_axes(ax)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=6.5,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
    )


def plot_branch_phase_calibration(ax: plt.Axes) -> None:
    """Panel (e): Parity contrast vs branch phase (initial calibration & sweep monitor)."""

    def get_bp_data(rid: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = load_experiment(rid, figure_id=FIGURE_ID)
        bp = r.axes["logical_gate_qec.LogicalGateQEC.branch_phase"]
        ap = r.axes["logical_gate_qec.LogicalGateQEC.analysis_phase"]
        par = r.channels["Parity"]
        par_err = r.channel_errors.get("Parity")

        bps = np.unique(bp)
        contrasts, contrast_errs = [], []
        for b in bps:
            m_75 = (bp == b) & (ap == 0.75)
            m_25 = (bp == b) & (ap == 0.25)
            p75 = par[m_75].mean()
            p25 = par[m_25].mean()
            contrasts.append(0.5 * (p75 - p25))
            e75 = (
                np.sqrt(np.mean(par_err[m_75] ** 2) / np.sum(m_75))
                if par_err is not None
                else 0.02
            )
            e25 = (
                np.sqrt(np.mean(par_err[m_25] ** 2) / np.sum(m_25))
                if par_err is not None
                else 0.02
            )
            contrast_errs.append(0.5 * np.hypot(e75, e25))

        return bps, np.array(contrasts), np.array(contrast_errs)

    def cos_model(b, c0, a, b0):
        return c0 + a * np.cos(2 * np.pi * (b - b0))

    grid_b = np.linspace(-0.05, 0.85, 200)

    # Initial calibration (RID 112769)
    bp1, c1, ce1 = get_bp_data(BRANCH_PHASE_CAL_RID)
    popt1, _ = curve_fit(cos_model, bp1, c1, p0=[0.75, 0.15, 0.25])
    ax.plot(grid_b, cos_model(grid_b, *popt1), color=COLOR_REC_OFF, lw=1.2, zorder=2)
    ax.errorbar(
        bp1,
        c1,
        yerr=ce1,
        fmt="o",
        color=COLOR_REC_OFF,
        markerfacecolor=COLOR_REC_OFF,
        markeredgecolor=COLOR_REC_OFF,
        markersize=3.6,
        capsize=1.8,
        elinewidth=0.8,
        zorder=3,
    )

    ax.set_xlabel(r"Branch phase $\phi_{\rm branch}$ (turns)")
    ax.set_ylabel("Parity contrast")
    ax.set_xlim(-0.05, 0.80)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75])
    ax.set_ylim(0.50, 1.00)
    style_data_axes(ax)


def plot_thermometry_panel(ax: plt.Axes) -> None:
    """Panel (f): Motional mode thermometry with horizontal legend above plot."""
    r_com = load_experiment(THERMOMETRY_COM_RID, figure_id=FIGURE_ID)
    t_com = r_com.axes["thermometry.SidebandThermometry.pulse_time"] * 1e6
    blue_com = r_com.channels["blue_readout_P_avg"]
    red_com = r_com.channels["red_readout_P_avg"]
    res_com = r_com.analysis_results
    fit_t_com = res_com.get("fit_time", t_com / 1e6) * 1e6
    fit_blue_com = res_com.get("blue_fit", np.ones_like(fit_t_com))
    fit_red_com = res_com.get("red_fit", np.ones_like(fit_t_com))

    r_str = load_experiment(THERMOMETRY_STR_RID, figure_id=FIGURE_ID)
    t_str = r_str.axes["thermometry.SidebandThermometry.pulse_time"] * 1e6
    blue_str = r_str.channels["blue_readout_P_avg"]
    red_str = r_str.channels["red_readout_P_avg"]
    res_str = r_str.analysis_results
    fit_t_str = res_str.get("fit_time", t_str / 1e6) * 1e6
    fit_blue_str = res_str.get("blue_fit", np.ones_like(fit_t_str))
    fit_red_str = res_str.get("red_fit", np.ones_like(fit_t_str))

    # COM Sidebands
    ax.plot(fit_t_com, fit_blue_com, color=COM_COLOR, lw=1.1, zorder=2)
    ax.errorbar(
        t_com,
        blue_com,
        fmt="o",
        color=COM_COLOR,
        markersize=2.8,
        capsize=1.5,
        elinewidth=0.7,
        label="COM BSB",
        zorder=3,
    )

    ax.plot(fit_t_com, fit_red_com, "--", color=COM_COLOR, lw=1.0, alpha=0.85, zorder=2)
    ax.errorbar(
        t_com,
        red_com,
        fmt="o",
        color=COM_COLOR,
        markerfacecolor="white",
        markeredgecolor=COM_COLOR,
        markersize=2.8,
        capsize=1.5,
        elinewidth=0.7,
        label="COM RSB",
        zorder=3,
    )

    # Stretch Sidebands
    ax.plot(fit_t_str, fit_blue_str, color=STR_COLOR, lw=1.1, zorder=2)
    ax.errorbar(
        t_str,
        blue_str,
        fmt="s",
        color=STR_COLOR,
        markersize=2.8,
        capsize=1.5,
        elinewidth=0.7,
        label="Str BSB",
        zorder=3,
    )

    ax.plot(fit_t_str, fit_red_str, "--", color=STR_COLOR, lw=1.0, alpha=0.85, zorder=2)
    ax.errorbar(
        t_str,
        red_str,
        fmt="s",
        color=STR_COLOR,
        markerfacecolor="white",
        markeredgecolor=STR_COLOR,
        markersize=2.8,
        capsize=1.5,
        elinewidth=0.7,
        label="Str RSB",
        zorder=3,
    )

    ax.set_xlabel(r"Sideband duration (µs)")
    ax.set_ylabel(r"$P_D$")
    ax.set_xlim(0, 310)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_ylim(-0.02, 1.04)
    style_data_axes(ax)

    # Legend horizontally placed above the axes area
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.2,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
    )


def plot_error_free_overhead(ax: plt.Axes) -> None:
    """Panel (g): Parity oscillations on healthy states with recovery off vs on."""
    r = load_experiment(HEALTHY_OVERHEAD_RID, figure_id=FIGURE_ID)
    rec = r.axes["logical_gate_qec.LogicalGateQEC.recovery_on"]
    phase = r.axes["logical_gate_qec.LogicalGateQEC.analysis_phase"]
    parity = r.channels["Parity"]
    par_err = r.channel_errors.get("Parity")

    def sin_fringe(p, a, phi0, c):
        return a * np.sin(2 * np.pi * (p - phi0)) + c

    grid_p = np.linspace(-0.1, 0.85, 200)

    for rec_val, col, fmt, name in [
        (0.0, COLOR_REC_OFF, "o", "Recovery off"),
        (1.0, COLOR_REC_ON, "s", "Recovery on"),
    ]:
        s = rec == rec_val
        p_pts = phase[s]
        y_pts = parity[s]
        ye_pts = par_err[s]
        u_phases = np.unique(p_pts)
        y_mean = np.array([y_pts[p_pts == u].mean() for u in u_phases])
        ye_mean = np.array(
            [
                np.sqrt(np.mean(ye_pts[p_pts == u] ** 2) / np.sum(p_pts == u))
                for u in u_phases
            ]
        )

        popt, _ = curve_fit(sin_fringe, u_phases, y_mean, p0=[0.95, 0.5, 0.0])

        ax.plot(
            grid_p,
            sin_fringe(grid_p, *popt),
            color=col,
            lw=1.2,
            linestyle="-" if rec_val == 0 else "--",
            zorder=2,
        )
        ax.errorbar(
            u_phases,
            y_mean,
            yerr=ye_mean,
            fmt=fmt,
            color=col,
            markerfacecolor=col,
            markeredgecolor=col,
            markersize=3.6,
            capsize=1.8,
            elinewidth=0.8,
            label=name,
            zorder=3,
        )

    ax.set_xlabel("Analysis phase (turns)")
    ax.set_ylabel("Parity")
    ax.set_xlim(-0.05, 0.80)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75])
    ax.set_ylim(-1.08, 1.08)
    style_data_axes(ax)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=6.5,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
    )


def build_figure(
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Build and export the multi-panel Methods QEC sequence figure."""
    apply_style()
    h0, h = 4.9, 3.7
    sc = h0 / h
    fig = plt.figure(figsize=(FULL_WIDTH, h))

    # Top row: mode participation, local-mode basis, and recovery diagram.
    gs_top = fig.add_gridspec(
        1, 3, left=0.02, right=0.985, top=0.98, bottom=0.56,
        width_ratios=[1.0, 1.0, 1.8], wspace=0.10,
    )
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])

    # Bottom row: 4 data panels
    gs_bot = fig.add_gridspec(
        1, 4, left=0.065, right=0.985, top=0.35 * sc, bottom=0.095 * sc, wspace=0.46
    )
    ax_i = fig.add_subplot(gs_bot[0, 0])
    ax_j = fig.add_subplot(gs_bot[0, 1])
    ax_k = fig.add_subplot(gs_bot[0, 2])
    ax_l = fig.add_subplot(gs_bot[0, 3])

    plot_trap_mode_participation(ax_a)
    plot_participation_vectors(ax_b)
    plot_energy_level_panel(ax_c)

    plot_frequency_calibration(ax_i)
    plot_branch_phase_calibration(ax_j)
    plot_thermometry_panel(ax_k)
    plot_error_free_overhead(ax_l)

    y_top = 0.972
    add_panel_label(fig, "a", x=ax_a.get_position().x0, y=y_top)
    add_panel_label(fig, "b", x=ax_b.get_position().x0, y=y_top)
    add_panel_label(fig, "c", x=ax_c.get_position().x0, y=y_top)
    for ax, lab in ((ax_i, "d"), (ax_j, "e"), (ax_k, "f"), (ax_l, "g")):
        add_panel_label(ax, lab, x=-0.22, y=1.04)

    if save:
        export_folder = Path(output_dir or (EXPORTS_DIR / "methods"))
        export_folder.mkdir(parents=True, exist_ok=True)
        pdf_path = export_folder / "fig_error_correction_sequence.pdf"
        png_path = export_folder / "fig_error_correction_sequence.png"
        fig.savefig(pdf_path)
        fig.savefig(png_path, dpi=300)
        print(f"Exported: {pdf_path}")
        print(f"Exported: {png_path}")

    return fig


if __name__ == "__main__":
    build_figure()
