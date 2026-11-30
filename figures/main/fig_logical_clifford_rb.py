"""Main text figure: Logical single-qubit Clifford randomized benchmarking with QEC.

Multi-panel structure:
  (a, b) Fault-tolerant and error-detectable Clifford RB, with shared
         logarithmic sequence-length and asinh error scales (linear near zero).
  (c) Injected-error QEC comparison.
  (d) Logical T gate process fidelity.
  (e, f) RB pulse sequence (example Clifford C09, SWAP_INNER and the inverse C16 as the runs play them,
         ``panel_pulses``) and QEC energy level diagram.

Generates:
  - exports/main/fig_logical_clifford_rb.pdf
  - exports/main/fig_logical_clifford_rb.png
"""

import json
from pathlib import Path
import sys
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from config import EXPORTS_DIR, RESULTS_DIR
from config.style import (
    COLORS,
    ERROR_DETECTED_EDGE_WIDTH,
    LOGICAL_STYLES,
    logical_legend,
    logical_errorbar_style,
    FULL_WIDTH,
    apply_style,
    add_panel_label,
    style_data_axes,
    style_figure_text,
    get_m_color,
)
from src.analysis.single_qubit.clifford_rb import (
    MultiSubspaceRBFitResult,
    fit_clifford_rb,
    save_clifford_rb_results,
)
from src.analysis.single_qubit.rb_qec import (
    DEFAULT_QEC_RIDS,
    RBQECAnalysisResult,
    analyze_rb_qec,
    leading_order_injected_jz_error,
    save_rb_qec_results,
)
from src.analysis.single_qubit.t_gate import (
    TGateCalibrationResult,
    analyze_t_gate_calibration,
    save_t_gate_results,
    wilson_score_interval,
)
from src.analysis.single_qubit.t_gate_spam import analyze_t_gate_spam_reference
from src.analysis.single_qubit.xdetect_clifford_rb import (
    XDetectRBFit,
    analyze_xdetect_rb,
    save_xdetect_rb_results,
)
from scipy.interpolate import CubicSpline

FIGURE_ID = "main.fig_logical_clifford_rb"

# Subspace and post-selection colours from the central logical-performance palette.
SUBSPACE_COLORS = {key: LOGICAL_STYLES[key]["color"]
                   for key in ("logical", "first_order", "second_order")}
POST_SELECTED_COLOR = LOGICAL_STYLES["error_detected"]["color"]
ERROR_DETECTED_COLOR = POST_SELECTED_COLOR

DEFAULT_CLIFFORD_RIDS = (110712, 110720, 110728, 110736)
DEFAULT_T_GATE_RID = 111199


def extend_curve(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    x_min: float = -0.02,
    x_max: float = 0.27,
    n_pts: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetrically extend an even curve f(-x) = f(x) past x=0 and smoothly extrapolate past x_max."""
    x_sym = np.concatenate([-x_orig[:0:-1], x_orig])
    y_sym = np.concatenate([y_orig[:0:-1], y_orig])
    cs = CubicSpline(x_sym, y_sym, bc_type="natural")
    x_eval = np.linspace(x_min, x_max, n_pts)
    return x_eval, cs(x_eval)


def wilson_infidelity_yerr(correct: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """Asymmetric 1-sigma Wilson errors on 1 - correct/trials."""
    fidelity = np.asarray(correct) / np.asarray(trials)
    lower, upper = np.array([
        wilson_score_interval(int(k), int(n)) for k, n in zip(correct, trials)
    ]).T
    return np.maximum([upper - fidelity, fidelity - lower], 0.0)


# ==============================================================================
# Panel (a): Clifford RB Error vs. Number of Cliffords (no errors/QEC)
# ==============================================================================
def plot_clifford_rb_panel(
    ax: plt.Axes,
    multi_res: MultiSubspaceRBFitResult,
) -> None:
    """Plot subspace errors with asymmetric 1-sigma Wilson measurement intervals."""
    ax.set_xscale("linear")
    ax.set_xlim(-0.5, 225.0)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.NullLocator())

    ax.set_xlabel("Number of Cliffords")
    ax.set_ylabel("Error")
    ax.set_ylim(-0.02, 0.82)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    style_data_axes(ax)

    # Extend fits beyond the displayed log-axis limits; axes clip the artists.
    max_length = max(r.unique_lengths.max() for r in multi_res.subspaces.values())
    m_dense = np.geomspace(0.5, max_length * 1.3, 500)

    # 1. Logical subspace: both Total Error and Post-selected Error
    if "logical" in multi_res.subspaces:
        log_res = multi_res["logical"]
        log_color = SUBSPACE_COLORS["logical"]
        post_color = POST_SELECTED_COLOR
        _, _, sub_fit, sub_err, f_fit, f_err = log_res.eval_with_uncertainty(m_dense)
        err_tot_fit = 1.0 - f_fit
        err_post_fit = sub_fit

        # Total error band & curve
        ax.fill_between(
            m_dense,
            np.clip(err_tot_fit - f_err, 0.0, 1.0),
            np.clip(err_tot_fit + f_err, 0.0, 1.0),
            color=log_color,
            alpha=0.18,
            edgecolor="none",
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            m_dense,
            err_tot_fit,
            "-",
            color=log_color,
            lw=1.0,
            label="Logical (total)",
            zorder=3,
        )
        ax.errorbar(
            log_res.unique_lengths,
            log_res.err_tot_meas,
            yerr=wilson_infidelity_yerr(log_res.total_zero, log_res.total_trials),
            fmt=LOGICAL_STYLES["logical"]["marker"],
            color=log_color,
            markerfacecolor=log_color,
            markeredgecolor=log_color,
            markersize=3.0,
            capsize=0,
            zorder=5,
        )

        # Post-selected error band & curve
        ax.fill_between(
            m_dense,
            np.clip(err_post_fit - sub_err, 0.0, 1.0),
            np.clip(err_post_fit + sub_err, 0.0, 1.0),
            color=post_color,
            alpha=0.12,
            edgecolor="none",
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            m_dense,
            err_post_fit,
            "--",
            color=post_color,
            lw=1.0,
            label="Logical (error detected)",
            zorder=3,
        )
        ax.errorbar(
            log_res.unique_lengths,
            log_res.err_post_meas,
            yerr=wilson_infidelity_yerr(log_res.total_zero, log_res.total_accepted),
            fmt=LOGICAL_STYLES["error_detected"]["marker"],
            color=post_color,
            markerfacecolor="white",
            markeredgecolor=post_color,
            markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
            markersize=3.0,
            capsize=0,
            zorder=5,
        )

    # 2. First order and Second order subspaces (total error only)
    for key, label, color in [
        ("first_order", "1st order error", SUBSPACE_COLORS["first_order"]),
        ("second_order", "2nd order error", SUBSPACE_COLORS["second_order"]),
    ]:
        if key not in multi_res.subspaces:
            continue
        sub_res = multi_res[key]
        _, _, _, _, f_fit, f_err = sub_res.eval_with_uncertainty(m_dense)
        err_fit = 1.0 - f_fit

        # 1-sigma uncertainty band
        ax.fill_between(
            m_dense,
            np.clip(err_fit - f_err, 0.0, 1.0),
            np.clip(err_fit + f_err, 0.0, 1.0),
            color=color,
            alpha=0.18,
            edgecolor="none",
            linewidth=0,
            zorder=1,
        )

        # Fit curve
        ax.plot(
            m_dense,
            err_fit,
            "-",
            color=color,
            lw=1.0,
            label=label,
            zorder=2,
        )

        # Measured points with errorbars
        ax.errorbar(
            sub_res.unique_lengths,
            sub_res.err_tot_meas,
            yerr=wilson_infidelity_yerr(sub_res.total_zero, sub_res.total_trials),
            fmt=LOGICAL_STYLES[key]["marker"],
            color=color,
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=3.0,
            capsize=0,
            zorder=4,
        )

    from matplotlib.lines import Line2D

    handles = []
    labels = []
    if "logical" in multi_res.subspaces:
        handles.append(
            Line2D(
                [0],
                [0],
                color=SUBSPACE_COLORS["logical"],
                linestyle="-",
                linewidth=1.0,
                marker=LOGICAL_STYLES["logical"]["marker"],
                markersize=3.0,
                markerfacecolor=SUBSPACE_COLORS["logical"],
                markeredgecolor=SUBSPACE_COLORS["logical"],
            )
        )
        labels.append("Logical (total)")
        handles.append(
            Line2D(
                [0],
                [0],
                color=POST_SELECTED_COLOR,
                linestyle="--",
                linewidth=1.0,
                marker=LOGICAL_STYLES["error_detected"]["marker"],
                markersize=3.0,
                markerfacecolor="white",
                markeredgecolor=POST_SELECTED_COLOR,
                markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
            )
        )
        labels.append("Logical (error detected)")

    for key, label, color in [
        ("first_order", "1st order error", SUBSPACE_COLORS["first_order"]),
        ("second_order", "2nd order error", SUBSPACE_COLORS["second_order"]),
    ]:
        if key in multi_res.subspaces:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle="-",
                    linewidth=1.0,
                    marker=LOGICAL_STYLES[key]["marker"],
                    markersize=3.0,
                    markerfacecolor=color,
                    markeredgecolor=color,
                )
            )
            labels.append(label)

    logical_legend(ax,
        handles=handles,
        labels=labels,
        loc="upper left",
        frameon=False,
        fontsize=6.2,
        handlelength=1.5,
        handletextpad=0.35,
        borderpad=0.15,
        labelspacing=0.25,
    )


def format_rb_comparison_axes(ax: plt.Axes, max_length: float) -> None:
    """Use identical scales for both codes, retaining zero-error measurements."""
    ax.set_xscale("log")
    ax.set_yscale("asinh", linear_width=0.005)
    ax.set_xlim(0.8, max_length * 1.2)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([tick for tick in (1, 10, 100, 1000) if tick <= max_length * 1.2])
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.yaxis.set_major_locator(ticker.FixedLocator([0, 0.005, 0.01, 0.03, 0.1, 0.3, 1]))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel("Number of Cliffords")
    ax.set_ylabel("Error")
    style_data_axes(ax)


def plot_xdetect_rb_panel(ax: plt.Axes, fit: XDetectRBFit) -> None:
    """Plot the dedicated error-detecting code with Wilson and bootstrap intervals."""
    from matplotlib.lines import Line2D

    m = np.geomspace(0.5, fit.lengths.max() * 1.3, 500)
    curves, bands, measured = fit.curves(m), fit.bands(m), fit.measured()
    handles = []
    for key, label, category in [
        ("raw", "Total", "logical"),
        ("post_selected", "Error detected", "error_detected"),
    ]:
        style = LOGICAL_STYLES[category]
        color, marker, linestyle = style["color"], style["marker"], style["linestyle"]
        face = logical_errorbar_style(category)["markerfacecolor"]
        edge = ERROR_DETECTED_EDGE_WIDTH if category == "error_detected" else 1.0
        lo, hi = bands[key]
        ax.fill_between(m, np.clip(1-hi, 0, 1), np.clip(1-lo, 0, 1),
                        color=color, alpha=0.18, linewidth=0)
        ax.plot(m, np.clip(1-curves[key], 0, 1), linestyle, color=color, lw=1.0)
        f, f_lo, f_hi = measured[key]
        ax.errorbar(fit.lengths, 1-f, yerr=[f_hi-f, f-f_lo], fmt=marker,
                    color=color, markerfacecolor=face, markeredgecolor=color,
                    markersize=3.0, markeredgewidth=edge, zorder=5)
        handles.append(Line2D([], [], color=color, linestyle=linestyle, marker=marker,
                              markerfacecolor=face, markeredgewidth=edge, markersize=3.0, lw=1.0, label=label))
    logical_legend(ax, handles=handles, loc="upper left", frameon=False, fontsize=6.2,
              handlelength=1.5, handletextpad=0.35, labelspacing=0.25)


# ==============================================================================
# Panel (c): Error after 15 Cliffords vs. Injected Error Probability
# ==============================================================================
def plot_qec_comparison_panel(
    ax: plt.Axes,
    result: RBQECAnalysisResult,
) -> None:
    """Plot measured m=15 errors and direct model endpoints versus injected noise."""
    sequence_length = 15
    measured = result.errors_at_length(sequence_length)
    color_raw = LOGICAL_STYLES["logical"]["color"]
    color_ec = LOGICAL_STYLES["error_corrected"]["color"]
    color_post = LOGICAL_STYLES["error_detected"]["color"]

    sigma_max = 0.262
    xlim = (-0.0025, leading_order_injected_jz_error(sigma_max))
    xticks = np.arange(0.0, 0.081, 0.02)

    exp_mod = result.expectation
    if exp_mod is not None:
        if exp_mod.endpoint_length != sequence_length:
            raise ValueError("Panel c requires model predictions after 15 Cliffords")
        def extend_probability_curve(values):
            # Transform only nonnegative sigma, then extrapolate in probability
            # coordinates into the small axis padding without folding the curve.
            sigma, model = extend_curve(exp_mod.sigmas, values, x_min=0.0, x_max=sigma_max)
            x_model = leading_order_injected_jz_error(sigma)
            x_plot = np.linspace(xlim[0] - 0.0025, xlim[1] + 0.0025, 500)
            display = CubicSpline(x_model, model)(x_plot)
            # A cubic extrapolation across the tightly spaced points near x=0
            # can turn sharply upward. Continue the small-noise slope linearly
            # into the unphysical negative-probability margin instead.
            near_zero = np.searchsorted(x_model, 0.001)
            slope = (model[near_zero] - model[0]) / (x_model[near_zero] - x_model[0])
            left = x_plot < 0.0
            display[left] = model[0] + slope * x_plot[left]
            return x_plot, np.clip(display, 0.0, 1.0)

        x_eval, sl_raw = extend_probability_curve(exp_mod.m10_off_central)
        _, sl_raw_lo = extend_probability_curve(exp_mod.m10_off_lo)
        _, sl_raw_hi = extend_probability_curve(exp_mod.m10_off_hi)

        _, sl_ec = extend_probability_curve(exp_mod.m10_on_central)
        _, sl_ec_lo = extend_probability_curve(exp_mod.m10_on_lo)
        _, sl_ec_hi = extend_probability_curve(exp_mod.m10_on_hi)

        # 16th-84th percentile confidence bands
        ax.fill_between(
            x_eval,
            sl_raw_lo,
            sl_raw_hi,
            color=color_raw,
            alpha=0.16,
            linewidth=0,
            zorder=1,
        )
        ax.fill_between(
            x_eval,
            sl_ec_lo,
            sl_ec_hi,
            color=color_ec,
            alpha=0.15,
            linewidth=0,
            zorder=1,
        )

        # Model curves
        ax.plot(x_eval, sl_raw, "-", color=color_raw, linewidth=1.0, zorder=3)
        ax.plot(x_eval, sl_ec, "-", color=color_ec, linewidth=1.0, zorder=3)

        # Post-selected model curve and band (QEC off with erasures excluded)
        if exp_mod.endpoint_off_post_central is not None:
            _, sl_post = extend_probability_curve(exp_mod.endpoint_off_post_central)
            _, sl_post_lo = extend_probability_curve(exp_mod.endpoint_off_post_lo)
            _, sl_post_hi = extend_probability_curve(exp_mod.endpoint_off_post_hi)

            ax.fill_between(
                x_eval,
                sl_post_lo,
                sl_post_hi,
                color=color_post,
                alpha=0.12,
                linewidth=0,
                zorder=1,
            )
            ax.plot(x_eval, sl_post, "--", color=color_post, linewidth=1.0, zorder=3)

    injected_errors = leading_order_injected_jz_error(result.sigmas)
    # Raw data points (QEC off)
    ax.errorbar(
        injected_errors,
        measured["qec_off"][0],
        yerr=measured["qec_off"][1],
        fmt=LOGICAL_STYLES["logical"]["marker"],
        markersize=3.2,
        color=color_raw,
        markerfacecolor=color_raw,
        markeredgecolor=color_raw,
        capsize=0,
        zorder=5,
    )
    # Error corrected data points (QEC on)
    ax.errorbar(
        injected_errors,
        measured["qec_on"][0],
        yerr=measured["qec_on"][1],
        fmt=LOGICAL_STYLES["error_corrected"]["marker"],
        markersize=3.2,
        color=color_ec,
        markerfacecolor=color_ec,
        markeredgecolor=color_ec,
        capsize=0,
        zorder=5,
    )

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            color=color_raw,
            linestyle="-",
            linewidth=1.0,
            marker=LOGICAL_STYLES["logical"]["marker"],
            markersize=3.2,
            markerfacecolor=color_raw,
            markeredgecolor=color_raw,
        ),
        Line2D(
            [0],
            [0],
            color=color_ec,
            linestyle="-",
            linewidth=1.0,
            marker=LOGICAL_STYLES["error_corrected"]["marker"],
            markersize=3.2,
            markerfacecolor=color_ec,
            markeredgecolor=color_ec,
        ),
    ]
    labels = ["Raw", "Error corrected"]

    # Post-selected data points (QEC off with erasures excluded)
    if "qec_off_post" in measured:
        ax.errorbar(
            injected_errors,
            measured["qec_off_post"][0],
            yerr=measured["qec_off_post"][1],
            fmt=LOGICAL_STYLES["error_detected"]["marker"],
            markersize=3.0,
            color=color_post,
            markerfacecolor="white",
            markeredgecolor=color_post,
            markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
            capsize=0,
            zorder=6,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=color_post,
                linestyle="--",
                linewidth=1.0,
                marker=LOGICAL_STYLES["error_detected"]["marker"],
                markersize=3.0,
                markerfacecolor="white",
                markeredgecolor=color_post,
                markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
            )
        )
        labels.append("Error detected")

    ax.set_xlabel(r"Injected $\hat{J}_z$ error per clifford")
    ax.set_ylabel("Error after 15 Cliffords")
    ax.set_xlim(xlim)
    ax.set_ylim(-0.015, 0.65)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    style_data_axes(ax)

    logical_legend(ax,
        handles=handles,
        labels=labels,
        loc="upper left",
        frameon=False,
        fontsize=6.2,
        handlelength=1.5,
        handletextpad=0.35,
        labelspacing=0.25,
    )


# ==============================================================================
# Panel (e): Energy Level Diagram of the QEC Sequence
# ==============================================================================
def plot_energy_level_panel(
    ax: plt.Axes,
) -> None:
    """Draw D5/2 Zeeman manifold, P3/2 manifold, Swap and Raman transfers."""
    ax.axis("off")
    ax.set_xlim(-3.05, 2.95)
    ax.set_ylim(-0.85, 2.45)

    rf_purple = mcolors.to_hex(cmr.guppy(0.58))
    beam1 = mcolors.to_hex(cmr.guppy(0.80))
    beam2 = mcolors.to_hex(cmr.guppy(1.00))
    color_blue = COLORS["blue"]
    color_err1 = get_m_color("-3/2")
    color_gray = "#B0B8C0"

    m_vals = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    delta_y = 0.14
    delta_mot = (
        0.1  # height of excited motional state above code state (closer to 5/2 states)
    )

    # 1. Draw Zeeman-shifted D5/2 levels with larger vertical spread
    for m in m_vals:
        y = m * delta_y
        is_code = abs(m) == 2.5
        is_err1 = abs(m) == 1.5
        col = color_blue if is_code else (color_err1 if is_err1 else color_gray)
        lw = 2.0 if (is_code or is_err1) else 1.2
        ax.plot([m - 0.32, m + 0.32], [y, y], color=col, lw=lw, zorder=2)

    # Excited motional states: closer to +/-5/2 states and dotted (not dashed)
    for m in [-2.5, 2.5]:
        y_mot = m * delta_y + delta_mot
        ax.plot(
            [m - 0.32, m + 0.32],
            [y_mot, y_mot],
            ":",
            color=color_blue,
            lw=1.0,
            zorder=2,
        )

    # State labels: located directly under each state, centered under each level line
    ax.text(
        -2.5,
        -2.5 * delta_y - 0.08,
        r"$|\mathbb{0}\rangle$",
        ha="center",
        va="top",
        fontsize=10,
        color=color_blue,
        fontweight="bold",
    )
    ax.text(
        2.5,
        2.5 * delta_y - 0.08,
        r"$|\mathbb{1}\rangle$",
        ha="center",
        va="top",
        fontsize=10,
        color=color_blue,
        fontweight="bold",
    )

    ax.text(
        -1.5,
        -1.5 * delta_y - 0.08,
        r"$|\mathcal{E}_1 \mathbb{0}\rangle$",
        ha="center",
        va="top",
        fontsize=10,
        color=color_err1,
        fontweight="bold",
    )
    ax.text(
        1.5,
        1.5 * delta_y - 0.08,
        r"$|\mathcal{E}_1 \mathbb{1}\rangle$",
        ha="center",
        va="top",
        fontsize=10,
        color=color_err1,
        fontweight="bold",
    )

    # Manifold label: D_5/2
    ax.text(
        -2.75,
        -0.0,
        r"$D_{5/2}$",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#283541",
    )

    # 2. Draw P_3/2 levels: m_J in {-3/2, -1/2, +1/2, +3/2}
    y_p32_base = 2.10
    delta_y_p = 0.06
    p_m_vals = [-1.5, -0.5, 0.5, 1.5]
    for m in p_m_vals:
        y_p = y_p32_base + m * delta_y_p
        ax.plot([m - 0.30, m + 0.30], [y_p, y_p], color="#444444", lw=1.6, zorder=2)

    # Manifold label: P_3/2
    ax.text(
        -2.0,
        y_p32_base - 0.04,
        r"$P_{3/2}$",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#283541",
    )

    # Dashed line below -3/2 and +3/2 that the Raman lines go through
    y_virt_line_m = 1.62
    y_virt_line_p = 1.80
    ax.plot(
        [-1.85, -1.15],
        [y_virt_line_m, y_virt_line_m],
        "--",
        color="#888888",
        lw=1.1,
        zorder=1,
    )
    ax.plot(
        [1.15, 1.85],
        [y_virt_line_p, y_virt_line_p],
        "--",
        color="#888888",
        lw=1.1,
        zorder=1,
    )

    # Swap curved/arc arrows: -3/2 -> -1/2 (left to right) and +3/2 -> +1/2 (right to left)
    arrow_swap_m = patches.FancyArrowPatch(
        (-1.5, -1.5 * delta_y + 0.04),
        (-0.6, -0.5 * delta_y + 0.04),
        connectionstyle="arc3,rad=-0.9",
        arrowstyle="-|>",
        mutation_scale=8.5,
        color=rf_purple,
        lw=1.2,
        zorder=4,
    )
    ax.add_patch(arrow_swap_m)

    arrow_swap_p = patches.FancyArrowPatch(
        (1.5, 1.5 * delta_y + 0.04),
        (0.6, 0.5 * delta_y + 0.04),
        connectionstyle="arc3,rad=0.9",
        arrowstyle="-|>",
        mutation_scale=8.5,
        color=rf_purple,
        lw=1.2,
        zorder=4,
    )
    ax.add_patch(arrow_swap_p)

    # "Swap" label in matching purple color placed safely above the left swap arrow arc
    ax.text(
        -1.3,
        -1.0 * delta_y + 0.38,
        "Swap",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=rf_purple,
    )

    # Raman transfer arrows mediated by virtual state, going through the dashed line:
    # E- branch: from -0.5 to peak (-1.5, y_peak_m), then down to excited motional state (-2.5, y_mot_m)
    y_peak_m = 1.6
    y_m12 = -0.5 * delta_y
    y_mot_m = -2.5 * delta_y + delta_mot
    ax.annotate(
        "",
        xy=(-1.5, y_peak_m),
        xytext=(-0.5, y_m12 + 0.04),
        arrowprops=dict(arrowstyle="->", color=beam1, lw=1.1, shrinkA=2, shrinkB=0),
    )
    ax.annotate(
        "",
        xy=(-2.5, y_mot_m + 0.00),
        xytext=(-1.5, y_peak_m),
        arrowprops=dict(arrowstyle="->", color=beam2, lw=1.1, shrinkA=0, shrinkB=2),
    )
    # E- label in matching blue beam1 color, positioned clear of arrows
    ax.text(
        -2.2,
        0.75,
        r"$E^-$",
        ha="right",
        va="center",
        fontsize=7.5,
        color=beam1,
        fontweight="bold",
    )

    # E+ branch: from +0.5 to peak (+1.5, y_peak_p), then down to excited motional state (+2.5, y_mot_p)
    y_peak_p = 1.8
    y_p12 = 0.5 * delta_y
    y_mot_p = 2.5 * delta_y + delta_mot
    ax.annotate(
        "",
        xy=(1.5, y_peak_p),
        xytext=(0.5, y_p12 + 0.04),
        arrowprops=dict(arrowstyle="->", color=beam1, lw=1.1, shrinkA=2, shrinkB=0),
    )
    ax.annotate(
        "",
        xy=(2.5, y_mot_p + 0.00),
        xytext=(1.5, y_peak_p),
        arrowprops=dict(arrowstyle="->", color=beam2, lw=1.1, shrinkA=0, shrinkB=2),
    )
    # E+ label in matching blue beam1 color, positioned clear of arrows
    ax.text(
        2.25,
        1.25,
        r"$E^+$",
        ha="left",
        va="center",
        fontsize=7.5,
        color=beam1,
        fontweight="bold",
    )


# ==============================================================================
# Panel (c): T gate Average Gate Fidelity Bar Graph
# ==============================================================================
def plot_t_gate_panel(
    ax: plt.Axes,
    t_res: TGateCalibrationResult,
    spam_reference: Optional[dict] = None,
) -> None:
    """Plot T gate average gate fidelity across logical, 1st, 2nd error, and error-detected subspaces."""
    subspaces = ["logical", "first_order", "second_order"]
    labels = ["Logical", "1st\norder", "2nd\norder"]
    x = np.arange(len(subspaces))

    # A wider outline leaves both logical estimates and their intervals visible.
    detected = t_res.subspaces["error_detected"]
    detected_bars = ax.bar(
        [0], [detected.f_state], width=0.68,
        yerr=[[detected.f_state_err_minus], [detected.f_state_err_plus]],
        facecolor=mcolors.to_rgba(ERROR_DETECTED_COLOR, 0.08),
        edgecolor=ERROR_DETECTED_COLOR,
        linewidth=0.8,
        error_kw=dict(lw=0.85, capthick=0.85, ecolor=ERROR_DETECTED_COLOR),
        zorder=3,
    )
    ax.bar(
        x, [t_res.subspaces[key].f_state for key in subspaces],
        yerr=np.array([
            [t_res.subspaces[key].f_state_err_minus for key in subspaces],
            [t_res.subspaces[key].f_state_err_plus for key in subspaces],
        ]),
        color=[SUBSPACE_COLORS[key] for key in subspaces],
        width=[0.42, 0.55, 0.55], edgecolor="#283541", linewidth=0.6,
        error_kw=dict(lw=0.85, capthick=0.85, ecolor="#283541"), zorder=4,
    )
    ax.legend([detected_bars[0]], ["Detected"], loc="upper left", frameon=False,
              fontsize=5.0, handlelength=0.8, handletextpad=0.25, borderpad=0,
              borderaxespad=0.25)

    for position, key in [(0, "error_detected"), *enumerate(subspaces)]:
        style = logical_errorbar_style(key)
        ax.plot([position], [t_res.subspaces[key].f_state], linestyle="none",
                marker=style["fmt"], color=style["color"], markerfacecolor=style["markerfacecolor"],
                markeredgewidth=style.get("markeredgewidth"), markersize=3.0, zorder=5)

    if spam_reference is not None:
        ax.axhspan(spam_reference["lower"], spam_reference["upper"],
                   color="#626D78", alpha=0.25, linewidth=0, zorder=5)
        ax.axhline(spam_reference["fidelity"], color="#4B5560", lw=0.65,
                   linestyle=":", zorder=6)

    ax.set_ylim(0.985, 1.000)
    ax.set_yticks([0.985, 0.990, 0.995, 1.000])
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("Average gate fidelity")
    ax.set_title(r"$T$ gate", fontsize=8.2, pad=4)
    style_data_axes(ax)


# ==============================================================================
# Panel (e): Full Logical Clifford RB Pulse Sequence Diagram
# ==============================================================================
# Example Clifford C09, its inverse C16 and SWAP_INNER as the RBQECOddRobust runs play them: C09 and C16 from the
# odd-robust library (variant "fast"), SWAP_INNER from the standard library, timed with the hardware settings of
# RID 110712 (RF pi time, ramp time, J_z^2 time look-up table; ``fig_single_qubit_gates.sequence_timeline``).
EXAMPLE_CLIFFORD, EXAMPLE_INVERSE = "C09", "C16"


def panel_pulses():
    """{name: (total duration in us, [(kind, start, duration, ramp)] of the RF and J_z^2 pulses)} for C09, C16 and
    SWAP_INNER."""
    from figures.methods.fig_single_qubit_gates import hardware_settings, load_clifford_table, sequence_timeline
    from src.analysis.single_qubit.rb_qec import CLIFFORD_LIBRARY_JSON, CLIFFORD_LIBRARY_VARIANT

    hw = hardware_settings()
    table = load_clifford_table()
    standard = json.loads((REPO_ROOT / CLIFFORD_LIBRARY_JSON).read_text())["gates"]
    swap_ops = [dict(op, phase_turns=op.get("phase_turns", 0.0))
                for op in standard["SWAP_INNER"][CLIFFORD_LIBRARY_VARIANT]["pulse_operations"]]
    out = {}
    for name, ops in ((EXAMPLE_CLIFFORD, table[EXAMPLE_CLIFFORD]["pulse_operations"]),
                      (EXAMPLE_INVERSE, table[EXAMPLE_INVERSE]["pulse_operations"]), ("SWAP_INNER", swap_ops)):
        total, segs = sequence_timeline(ops, hw)
        out[name] = (total, [(sg["kind"], sg["start"], sg["dur"], sg.get("ramp", 0.0))
                             for sg in segs if sg["kind"] in ("RF", "JZ2")])
    return out


def draw_pulse_sequence_panel(
    ax: plt.Axes,
) -> None:
    """Draw full logical Clifford RB pulse sequence into ax."""
    ax.axis("off")

    rf_purple = mcolors.to_hex(cmr.guppy(0.58))  # Purple for RF
    beam1 = mcolors.to_hex(cmr.guppy(0.80))  # Blue for Raman 1 (shaped)
    beam2 = mcolors.to_hex(cmr.guppy(1.00))  # Teal for Raman 2 (square)
    ink = "#283541"
    muted = "#67727C"
    rule = "#DCE1E5"

    # Darker background palettes, almost as dark as pulses, with slightly darker pulses
    cliff_bg = "#D9884E"
    cliff_edge = "#BF5C1C"
    cliff_pulse = "#BF5C1C"

    swap_bg = "#A378BA"
    swap_edge = "#723694"
    swap_pulse = "#723694"

    lanes = {"RF": 1.62, "Raman 1": 0.86, "Raman 2": 0.10}
    h = 0.52

    # Timings and scaling: composite pulse blocks are compact while single pulses (E RF kick, E-/E+ sidebands) are spacious
    t_rf_kick = 9.5
    gap_err_cliff = 5.0
    pulses = panel_pulses()
    cliff_scale = 0.26
    c09_duration = pulses[EXAMPLE_CLIFFORD][0] * cliff_scale
    cinv_duration = pulses[EXAMPLE_INVERSE][0] * cliff_scale

    swap_scale = 0.38
    swap_duration = pulses["SWAP_INNER"][0] * swap_scale
    sb_e_minus_dur = 21.0
    branch_gap = 2.0
    sb_e_plus_dur = 20.0

    x_err_start = 5.0
    x_err_end = x_err_start + t_rf_kick
    error_pad = 2.0

    x_c_start = x_err_end + gap_err_cliff
    x_c_end = x_c_start + c09_duration
    cliff_pad = 1.6

    # Repeated sequence brackets [ ... ]^times n
    bracket_l = x_err_start - 2.8
    bracket_r = x_c_end + cliff_pad + 1.8

    # Optional QEC block positions (applied before inverting Clifford, ample space for \times n)
    x_qec_start = bracket_r + 11.0
    x_swap_start = x_qec_start + 2.5
    x_swap_end = x_swap_start + swap_duration
    swap_pad = 1.4

    x_sb1_start = x_swap_end + 3.5
    x_sb1_end = x_sb1_start + sb_e_minus_dur
    x_sb2_start = x_sb1_end + branch_gap
    x_sb2_end = x_sb2_start + sb_e_plus_dur
    x_qec_end = x_sb2_end + 3.0

    # Inverse Clifford block positions (applied at the end of RB sequence)
    x_cinv_start = x_qec_end + 7.0
    x_cinv_end = x_cinv_start + cinv_duration

    total_x_end = x_cinv_end + cliff_pad + 6.0

    ax.set_xlim(-16.0, total_x_end)
    ax.set_ylim(-0.25, 2.80)

    # Lane rules and labels
    for lane, y in lanes.items():
        ax.hlines(y, 0.0, total_x_end - 4.0, color=rule, lw=0.6, zorder=1)
        ax.text(-2.0, y + h / 2, lane, ha="right", va="center", fontsize=6.5, color=ink)

    # Functions for inside Clifford, Inverse Clifford, and Swap
    def draw_shaped_rf_inside(t0, w, color, amp=1.0, t_ramp=None):
        y = lanes["RF"]
        if t_ramp is None or t_ramp >= w / 2.0:
            ts = np.linspace(0, 1, 100)
            xs = t0 + w * ts
            env = np.sin(np.pi * ts) ** 2
        else:
            t_flat = w - 2.0 * t_ramp
            n_ramp = 30
            ts_rise = np.linspace(0, t_ramp, n_ramp)
            env_rise = np.sin(0.5 * np.pi * ts_rise / t_ramp) ** 2
            ts_flat = np.array([t_ramp, t_ramp + t_flat])
            env_flat = np.array([1.0, 1.0])
            ts_fall = np.linspace(0, t_ramp, n_ramp)
            env_fall = np.cos(0.5 * np.pi * ts_fall / t_ramp) ** 2
            ts = np.concatenate([ts_rise, ts_flat, t_ramp + t_flat + ts_fall])
            env = np.concatenate([env_rise, env_flat, env_fall])
            xs = t0 + ts
        ax.fill_between(
            xs, y, y + h * amp * env, color=color, alpha=0.92, linewidth=0, zorder=3
        )

    def draw_rect_pulse_inside(t0, w, lane, color, amp=1.0):
        y = lanes[lane]
        ax.fill_between(
            [t0, t0 + w], y, y + h * amp, color=color, alpha=0.92, linewidth=0, zorder=3
        )

    def draw_rounded_box(x, y, w, h_box, rx=1.6, ry=0.08, facecolor="none", edgecolor="none", lw=1.0, zorder=2):
        """Draw a rectangle with smoothly rounded corners using cubic Bezier arcs."""
        from matplotlib.path import Path as MPath

        k = 0.55228475
        verts = [
            (x + rx, y),
            (x + w - rx, y),
            (x + w - rx + k * rx, y),
            (x + w, y + ry - k * ry),
            (x + w, y + ry),
            (x + w, y + h_box - ry),
            (x + w, y + h_box - ry + k * ry),
            (x + w - rx + k * rx, y + h_box),
            (x + w - rx, y + h_box),
            (x + rx, y + h_box),
            (x + rx - k * rx, y + h_box),
            (x, y + h_box - ry + k * ry),
            (x, y + h_box - ry),
            (x, y + ry),
            (x, y + ry - k * ry),
            (x + rx - k * rx, y),
            (x + rx, y),
        ]
        codes = [
            MPath.MOVETO,
            MPath.LINETO,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.LINETO,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.LINETO,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.LINETO,
            MPath.CURVE4,
            MPath.CURVE4,
            MPath.CURVE4,
        ]
        patch = patches.PathPatch(
            MPath(verts, codes),
            facecolor=facecolor,
            edgecolor=edgecolor,
            lw=lw,
            zorder=zorder,
        )
        ax.add_patch(patch)
        return patch

    optional_y_bot = lanes["Raman 2"] - 0.06
    optional_y_top = lanes["RF"] + h + 0.22

    def draw_optional_region(start, end):
        ax.add_patch(patches.Rectangle(
            (start, optional_y_bot), end - start, optional_y_top - optional_y_bot,
            facecolor="#FAFBFD", edgecolor="#D0D7DE",
            linestyle=(0, (3, 3)), lw=0.75, zorder=0,
        ))

    # 1. Optional Jz error region across all three lanes, with a solid RF pulse.
    draw_optional_region(x_err_start - error_pad, x_err_end + error_pad)
    ax.add_patch(
        patches.Rectangle(
            (x_err_start, lanes["RF"]),
            t_rf_kick,
            h,
            facecolor=mcolors.to_rgba(rf_purple, 0.18),
            edgecolor="none",
            zorder=2,
        )
    )
    ax.plot(
        [x_err_start, x_err_start, x_err_start + t_rf_kick, x_err_start + t_rf_kick],
        [lanes["RF"], lanes["RF"] + h, lanes["RF"] + h, lanes["RF"]],
        color=rf_purple,
        linestyle="-",
        lw=1.05,
        solid_capstyle="round",
        zorder=3,
    )
    ax.text(
        x_err_start + t_rf_kick / 2,
        lanes["RF"] + h / 2,
        r"$\hat{\mathcal{E}}$",
        ha="center",
        va="center",
        fontsize=7.2,
        color=rf_purple,
        zorder=4,
    )

    # 2. Logical Clifford block (darker orange background, slightly darker pulses, rounded corners)
    cliff_y_bot = lanes["Raman 1"] - 0.06
    cliff_y_top = lanes["RF"] + h + 0.06
    cliff_height = cliff_y_top - cliff_y_bot
    draw_rounded_box(
        x_c_start - cliff_pad,
        cliff_y_bot,
        c09_duration + 2 * cliff_pad,
        cliff_height,
        rx=1.6,
        ry=0.08,
        facecolor=cliff_bg,
        edgecolor=cliff_edge,
        lw=0.75,
        zorder=2,
    )

    for ptype, t_rel, dur, *rest in pulses[EXAMPLE_CLIFFORD][1]:
        t_pos = x_c_start + t_rel * cliff_scale
        d_scaled = dur * cliff_scale
        if ptype == "RF":
            t_ramp_scaled = (rest[0] * cliff_scale) if rest else None
            draw_shaped_rf_inside(
                t_pos, d_scaled, color=cliff_pulse, amp=0.90, t_ramp=t_ramp_scaled
            )
        elif ptype == "JZ2":
            draw_rect_pulse_inside(
                t_pos, d_scaled, "Raman 1", color=cliff_pulse, amp=1.0
            )

    # 3. Repeated sequence brackets (lighter weight bracket: lw=0.75)
    y_b_bot = lanes["Raman 1"] - 0.12
    y_b_top = lanes["RF"] + h + 0.14
    arm = 1.8
    ax.plot(
        [bracket_l + arm, bracket_l, bracket_l, bracket_l + arm],
        [y_b_top, y_b_top, y_b_bot, y_b_bot],
        color=ink,
        lw=0.75,
        zorder=5,
    )
    ax.plot(
        [bracket_r - arm, bracket_r, bracket_r, bracket_r - arm],
        [y_b_top, y_b_top, y_b_bot, y_b_bot],
        color=ink,
        lw=0.75,
        zorder=5,
    )
    ax.text(
        bracket_r + 1.0,
        y_b_top - 0.02,
        r"$^{\times n}$",
        ha="left",
        va="center",
        fontsize=8.5,
        color=ink,
        fontweight="bold",
        zorder=5,
    )

    # 4. Optional QEC Block (applied after sequence repetitions and before inverting Clifford)
    draw_optional_region(x_qec_start, x_qec_end)

    # (a) State-swap sequence (darker lavender block, slightly darker purple pulses, rounded corners)
    swap_box = draw_rounded_box(
        x_swap_start - swap_pad,
        cliff_y_bot,
        swap_duration + 2 * swap_pad,
        cliff_height,
        rx=1.6,
        ry=0.08,
        facecolor=swap_bg,
        edgecolor=swap_edge,
        lw=0.65,
        zorder=2,
    )
    ax.add_patch(swap_box)
    ax.text(
        x_swap_start + swap_duration / 2,
        cliff_y_top + 0.06,
        "State swap",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=swap_pulse,
        zorder=4,
        bbox=dict(boxstyle="square,pad=0.1", fc="#FAFBFD", ec="none"),
    )

    for ptype, t_rel, dur, _ in pulses["SWAP_INNER"][1]:
        t_pos = x_swap_start + t_rel * swap_scale
        d_scaled = dur * swap_scale
        if ptype == "RF":
            draw_shaped_rf_inside(t_pos, d_scaled, color=swap_pulse, amp=0.90)
        elif ptype == "JZ2":
            draw_rect_pulse_inside(
                t_pos, d_scaled, "Raman 1", color=swap_pulse, amp=1.0
            )

    # (b) Sequential Raman sideband recovery pulses
    def draw_sideband_raman1_usual(t0, w, amp_ratio, top_label):
        """Draw smooth trapezoid shaped Raman 1 pulse matching main text styling."""
        y = lanes["Raman 1"]
        peak_h = h * amp_ratio
        ts = np.linspace(0, 1, 120)
        xs = t0 + w * ts
        ramp_frac = 0.18
        rise = ts < ramp_frac
        fall = ts > (1.0 - ramp_frac)
        plateau = (~rise) & (~fall)
        env = np.zeros_like(ts)
        env[rise] = np.sin(0.5 * np.pi * ts[rise] / ramp_frac) ** 2
        env[plateau] = 1.0
        env[fall] = (
            np.cos(0.5 * np.pi * (ts[fall] - (1.0 - ramp_frac)) / ramp_frac) ** 2
        )

        upper = y + peak_h * env
        ax.fill_between(xs, y, upper, color=beam1, alpha=0.19, linewidth=0, zorder=2)
        ax.plot(xs, upper, color=beam1, lw=1.05, solid_capstyle="round", zorder=3)
        if top_label:
            ax.text(
                t0 + w / 2,
                y + peak_h + 0.08,
                top_label,
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=beam1,
                zorder=4,
            )

    def draw_sideband_raman2_usual(t0, w):
        """Draw coincident rectangular Raman 2 pulse with usual outline and rounded cap styling."""
        y = lanes["Raman 2"]
        h_box = h * 0.88
        rounding = min(w * 0.025, h_box * 0.05)
        rx, ry = rounding, rounding
        theta = np.linspace(0, np.pi / 2, 24)
        left_x = t0 + rx * (1 - np.cos(theta))
        top_left_y = y + h_box - ry + ry * np.sin(theta)
        ax.fill_between(
            [t0, t0 + w], y, y + h_box, color=beam2, alpha=0.19, linewidth=0, zorder=2
        )
        ax.plot(
            np.r_[t0, left_x, t0 + w - rx, t0 + w - left_x[::-1] + t0, t0 + w],
            np.r_[y, top_left_y, y + h_box, top_left_y[::-1], y],
            color=beam2,
            lw=1.0,
            solid_capstyle="round",
            zorder=3,
        )

    # E- pulse
    draw_sideband_raman1_usual(
        x_sb1_start, sb_e_minus_dur, amp_ratio=0.82, top_label=r"$E^-$"
    )
    draw_sideband_raman2_usual(x_sb1_start, sb_e_minus_dur)

    # E+ pulse
    draw_sideband_raman1_usual(
        x_sb2_start, sb_e_plus_dur, amp_ratio=0.68, top_label=r"$E^+$"
    )
    draw_sideband_raman2_usual(x_sb2_start, sb_e_plus_dur)

    # 5. Inverse Clifford block (same styling as logical Clifford)
    draw_rounded_box(
        x_cinv_start - cliff_pad,
        cliff_y_bot,
        cinv_duration + 2 * cliff_pad,
        cliff_height,
        rx=1.6,
        ry=0.08,
        facecolor=cliff_bg,
        edgecolor=cliff_edge,
        lw=0.75,
        zorder=2,
    )

    for ptype, t_rel, dur, *rest in pulses[EXAMPLE_INVERSE][1]:
        t_pos = x_cinv_start + t_rel * cliff_scale
        d_scaled = dur * cliff_scale
        if ptype == "RF":
            t_ramp_scaled = (rest[0] * cliff_scale) if rest else None
            draw_shaped_rf_inside(
                t_pos, d_scaled, color=cliff_pulse, amp=0.90, t_ramp=t_ramp_scaled
            )
        elif ptype == "JZ2":
            draw_rect_pulse_inside(
                t_pos, d_scaled, "Raman 1", color=cliff_pulse, amp=1.0
            )

    # 6. Top group brackets
    y_grp_foot = 2.44
    y_grp_bar = 2.50
    y_grp_label = 2.54

    def draw_group_bracket(start, end, label):
        ax.plot(
            [start, start, end, end],
            [y_grp_foot, y_grp_bar, y_grp_bar, y_grp_foot],
            color=muted,
            lw=0.7,
            zorder=5,
        )
        ax.text(
            (start + end) / 2,
            y_grp_label,
            label,
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=ink,
            zorder=5,
        )

    draw_group_bracket(
        x_err_start - error_pad, x_err_end + error_pad, r"$\hat{J}_z$ error"
    )
    draw_group_bracket(x_c_start - cliff_pad, x_c_end + cliff_pad, "Logical Clifford")
    draw_group_bracket(x_qec_start, x_qec_end, "QEC")
    draw_group_bracket(x_cinv_start - cliff_pad, x_cinv_end + cliff_pad, "Inverse Clifford")

    # Time axis arrow
    time_y = -0.16
    ax.annotate(
        "",
        xy=(total_x_end - 4.0, time_y),
        xytext=(0.0, time_y),
        arrowprops={"arrowstyle": "->", "color": muted, "lw": 0.65},
    )


# ==============================================================================
# Master Figure Builder
# ==============================================================================
def build_figure(
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> Tuple[plt.Figure, MultiSubspaceRBFitResult, RBQECAnalysisResult, TGateCalibrationResult]:
    """Build the publication-quality main text figure for logical single-qubit Cliffords with QEC."""
    apply_style()

    # 1. Load & fit Clifford RB data across subspaces (odd-robust RIDs 110712, 110720, 110728, 110736)
    clifford_rb_res = fit_clifford_rb(DEFAULT_CLIFFORD_RIDS)
    if save:
        save_clifford_rb_results(
            clifford_rb_res,
            output_dir=RESULTS_DIR,
            rids=DEFAULT_CLIFFORD_RIDS,
        )

    # 2. Analyze RB QEC comparison data (with and without QEC vs sigma)
    rb_qec_res = analyze_rb_qec(
        rids=DEFAULT_QEC_RIDS,
    )
    if save:
        save_rb_qec_results(
            rb_qec_res,
            json_path=RESULTS_DIR / "rb_qec_results.json",
            txt_path=RESULTS_DIR / "rb_qec_results.txt",
        )

    # 3. Analyze T gate process fidelity calibration across subspaces (RID 111199)
    t_gate_res = analyze_t_gate_calibration(DEFAULT_T_GATE_RID)
    spam_reference = analyze_t_gate_spam_reference(t_gate_rid=DEFAULT_T_GATE_RID,
                                                   figure_id=FIGURE_ID)
    if save:
        save_t_gate_results(t_gate_res)

    # Dedicated error-detecting code; use the main figure ID for provenance.
    xdetect_res = analyze_xdetect_rb(figure_id=FIGURE_ID)
    if save:
        save_xdetect_rb_results(xdetect_res, output_dir=RESULTS_DIR)

    # Four compact data panels above the sequence and energy-level diagrams.
    fig = plt.figure(figsize=(FULL_WIDTH, 3.95))
    top, bottom = 0.88, 0.48
    ax_a = fig.add_axes([0.065, bottom, 0.215, top - bottom])
    ax_b = fig.add_axes([0.305, bottom, 0.215, top - bottom], sharey=ax_a)
    ax_c = fig.add_axes([0.595, bottom, 0.195, top - bottom])
    ax_d = fig.add_axes([0.875, bottom, 0.115, top - bottom])
    gs_bot = fig.add_gridspec(1, 2, left=0.002, right=0.992, top=0.34,
                             bottom=0.025, wspace=0.04, width_ratios=[3.1, 1])
    ax_e = fig.add_subplot(gs_bot[0, 0])
    ax_f = fig.add_subplot(gs_bot[0, 1])

    plot_clifford_rb_panel(ax_a, clifford_rb_res)
    plot_xdetect_rb_panel(ax_b, xdetect_res)
    correctable_max = max(r.unique_lengths.max() for r in clifford_rb_res.subspaces.values())
    format_rb_comparison_axes(ax_a, correctable_max)
    format_rb_comparison_axes(ax_b, xdetect_res.lengths.max())
    ax_b.set_ylabel("")
    ax_b.tick_params(labelleft=False)
    # Keep the paired RB axes legible at two-column manuscript width.
    for text in ax_a.get_legend().get_texts():
        text.set_fontsize(5.5)
    plot_qec_comparison_panel(ax_c, rb_qec_res)
    for text in ax_c.get_legend().get_texts():
        text.set_fontsize(5.3)
    ax_c.set_xticks([0, 0.04, 0.08])
    ax_c.set_xlabel("Injected $\\hat{J}_z$ error\nper Clifford")
    plot_t_gate_panel(ax_d, t_gate_res, spam_reference=spam_reference)
    ax_d.set_title("")
    ax_d.tick_params(axis="y", labelsize=6)
    ax_d.tick_params(axis="x", labelsize=5.5, top=False)
    ax_d.set_ylabel(r"Average $T$ gate fidelity", labelpad=2)
    for ax, label in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
        left = ax.get_position().x0
        add_panel_label(fig, label, x=left if label == "b" else left - 0.035, y=top + 0.01)

    draw_pulse_sequence_panel(ax_e)
    plot_energy_level_panel(ax_f)
    add_panel_label(fig, "e", x=0.008, y=0.36, va="top")
    add_panel_label(fig, "f", x=ax_f.get_position().x0, y=0.36, va="top")
    style_figure_text(fig)

    # Save exports
    if save:
        export_folder = Path(output_dir or (EXPORTS_DIR / "main"))
        export_folder.mkdir(parents=True, exist_ok=True)

        pdf_path = export_folder / "fig_logical_clifford_rb.pdf"
        png_path = export_folder / "fig_logical_clifford_rb.png"
        fig.savefig(pdf_path, dpi=600)
        fig.savefig(png_path, dpi=600)
        print(f"Exported: {pdf_path}")
        print(f"Exported: {png_path}")

    return fig, clifford_rb_res, rb_qec_res, t_gate_res


if __name__ == "__main__":
    build_figure()
