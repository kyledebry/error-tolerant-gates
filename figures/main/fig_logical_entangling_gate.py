"""Figure 2: two-ion error correction and its recovery mechanism.

(a) Bell-state parity; (b) intensity-error correction; (c) motional-kick correction;
(d) pulse sequence including optional correction; (e) condensed two-mode recovery.
Randomized benchmarking is rendered in Figure 1 through the shared helper below.
"""

from pathlib import Path
import sys
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from config import EXPORTS_DIR
from config.style import (
    COLORS,
    ERROR_DETECTED_EDGE_WIDTH,
    FULL_WIDTH,
    LOGICAL_STYLES,
    add_panel_label,
    apply_style,
    logical_curve_style,
    style_data_axes,
    style_figure_text,
)
from figures.panels.sweep_marker_styles import (
    STYLES,
)
from figures.panels.kick_sweep_axis import KICK_MAX_US
from src.analysis.benchmarking.bell_state_fidelity import (
    LogicalGateFidelityResult,
    fit_direct_logical_gate_fidelity,
    pool_repeats,
)
from src.analysis.error_injection.kick_model import KickModelResult, analyze_kick_model
from src.analysis.error_injection.kick_sweep import SCAN_RIDS, KickSweepResult, analyze_kick_sweep
from src.analysis.benchmarking.parity import ParityFitResult, fit_parity_scan
from src.analysis.benchmarking.ssb import FIG2_POOL, SSBResult, analyze_ssb, quoted_fit, save_ssb_results
from src.analysis.benchmarking.slerb import SLERBResult, analyze_slerb, save_slerb_results
from figures.panels.parity_panel import plot_parity_panel
from figures.panels.bloch_sphere import COLORS as STATE_COLORS
from src.analysis.error_injection.power_sweep import analyze_power_sweep
from src.analysis.error_injection.power_model import analyze_power_model
from figures.panels.power_sweep_panel import (
    X_MAX_PERCENT, plot_power_sweep_panel, draw_two_ion_recovery, draw_power_parity_inset,
    color_power_parity_inset,
)
from figures.panels.pulse_sequence_panel import draw_pulse_sequence
from src.data.loader import load_experiment

FIGURE_ID = "main.fig_logical_entangling_gate"
RB_MARKER_OFFSET = 0.0  # SSB markers at their integer gate counts
SSB_COLOR = COLORS["green"]
SSB_MARKER = "D"

# Canonical RIDs for main figure
RAW_GATE_PARITY_RID = 107616
ED_GATE_POP_RID = 112971
ED_GATE_PARITY_RIDS = (112965, 112968)


def plot_combined_parity_panel(
    ax: plt.Axes,
    raw_run,
    ec_run,
    ec_fit: ParityFitResult,
) -> Tuple[ParityFitResult, ParityFitResult]:
    """Plot overlaid raw and error-detected parity scans on a shared panel without annotations."""
    raw_color = LOGICAL_STYLES["logical"]["color"]
    ec_color = LOGICAL_STYLES["error_detected"]["color"]

    # Compute unshifted fits to determine shift aligning raw minimum pi/2 from EC minimum
    fit_raw_unwrapped = fit_parity_scan(raw_run.analysis_phase_rad, raw_run.parity, raw_run.parity_err, in_radians=True)
    fit_ec_unwrapped = ec_fit

    x_fine = np.linspace(0, 2.0 * np.pi, 20000)
    min_ec = float(x_fine[np.argmin(fit_ec_unwrapped.eval(x_fine))])
    min_raw = float(x_fine[np.argmin(fit_raw_unwrapped.eval(x_fine))])
    target_min_raw = (min_ec + np.pi / 2.0) % (2.0 * np.pi)
    shift_rad = target_min_raw - min_raw

    fit_raw = plot_parity_panel(
        ax=ax,
        run=raw_run,
        fit=fit_raw_unwrapped,
        color=raw_color,
        show_ylabel=True,
        marker=LOGICAL_STYLES["logical"]["marker"],
        phase_shift=shift_rad,
    )

    fit_ec = plot_parity_panel(
        ax=ax,
        run=ec_run,
        fit=fit_ec_unwrapped,
        color=ec_color,
        show_ylabel=False,
        marker=LOGICAL_STYLES["error_detected"]["marker"],
        markerfacecolor="white",
        markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
        fit_linestyle=LOGICAL_STYLES["error_detected"]["linestyle"],
        phase_shift=0.0,
    )

    style_data_axes(ax)
    return fit_raw, fit_ec


def plot_kick_sweep_panel(
    ax: plt.Axes,
    result: KickSweepResult,
    model: KickModelResult,
) -> None:
    """Plot logical Bell state infidelity vs mid-gate COM kick |alpha| with dual x-axis."""
    rate = result.alpha_per_us
    x_model = model.kick_time_us * rate
    for key, style in STYLES.items():
        color = style["color"]
        ax.fill_between(
            x_model,
            1 - model.upper[key],
            1 - model.lower[key],
            color=color,
            alpha=0.16,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            x_model,
            1 - model.expected[key],
            **logical_curve_style(key),
            linewidth=1.0,
            zorder=2,
        )
        ax.errorbar(
            result.alpha,
            1 - result.fidelity[key],
            yerr=result.fidelity_yerr(key, infidelity=True),
            markersize=3.2,
            zorder=3,
            **style,
        )
    ax.set_xlabel(r"Mid-gate kick $|\alpha|$")
    ax.set_ylabel("Logical Bell state infidelity")
    ax.set_xlim(0.0, KICK_MAX_US * rate)
    ax.set_ylim(bottom=-0.02)
    style_data_axes(ax, top=False)

    top = ax.secondary_xaxis("top", functions=(lambda a: a / rate, lambda t: t * rate))
    top.tick_params(which="both", bottom=False)
    top.set_xlabel("Kick duration (µs)")


def draw_kick_detected_inset(ax: plt.Axes, result: KickSweepResult, model: KickModelResult,
                             bounds) -> plt.Axes:
    """Inset resolving the error-detected (accepted-shot) infidelity in percent."""
    style = STYLES["detected"]
    color = style["color"]
    rate = result.alpha_per_us
    inset = ax.inset_axes(bounds)
    x_model = model.kick_time_us * rate
    inset.fill_between(x_model, 100 * (1 - model.upper["detected"]), 100 * (1 - model.lower["detected"]),
                       color=color, alpha=0.16, linewidth=0)
    inset.plot(x_model, 100 * (1 - model.expected["detected"]), **logical_curve_style("detected"), linewidth=1.0)
    inset.errorbar(result.alpha, 100 * (1 - result.fidelity["detected"]),
                   yerr=100 * result.fidelity_yerr("detected", infidelity=True), markersize=3.0, **style)
    inset.set(xlim=ax.get_xlim(), ylim=(-0.3, 2), yticks=[0, 1, 2])
    inset.xaxis.set_major_locator(ticker.MultipleLocator(.5))
    inset.set_ylabel("Infidelity (%)", fontsize=6, labelpad=2)
    style_data_axes(inset, top=False)
    inset.tick_params(axis="both", labelsize=5.5, pad=1.5, length=2, right=False)
    for side in ("top", "right"):
        inset.spines[side].set_visible(False)
    color_inset(inset)
    return inset


def color_inset(inset: plt.Axes) -> None:
    """Error-detected blue for every inset element; reapply after style_figure_text."""
    color = STYLES["detected"]["color"]
    inset.yaxis.label.set_color(color)
    inset.tick_params(axis="both", which="both", colors=color)
    for spine in inset.spines.values():
        spine.set_color(color)


def plot_ssb_series(ax_top: plt.Axes, ax_bottom: plt.Axes, ssb: SSBResult, n_eval: np.ndarray) -> None:
    """Add SSB conditional error (1-sigma band of the fit, r >= 0) and acceptance to the RB axes."""
    n_data = np.array([c.n_gates for c in ssb.cells], dtype=float) + RB_MARKER_OFFSET
    err = np.array([c.error_rate * 100.0 for c in ssb.cells])
    bounds = np.array([c.error_interval for c in ssb.cells]) * 100.0
    ax_top.fill_between(ssb.curve_gates, ssb.curve_lower * 100.0, ssb.curve_upper * 100.0,
                        color=SSB_COLOR, alpha=0.18, linewidth=0, zorder=1)
    ax_top.plot(n_eval, ssb.error_curve(n_eval) * 100.0, color=SSB_COLOR, linestyle="--",
                linewidth=1.1, zorder=2)
    ax_top.errorbar(n_data, err, yerr=[err - bounds[:, 0], bounds[:, 1] - err], fmt=SSB_MARKER,
                    color=SSB_COLOR, markerfacecolor="white", markeredgecolor=SSB_COLOR,
                    markeredgewidth=ERROR_DETECTED_EDGE_WIDTH, markersize=3.2, capsize=0, zorder=3)
    acc = np.array([c.acceptance_rate * 100.0 for c in ssb.cells])
    acc_bounds = np.array([c.acceptance_interval for c in ssb.cells]) * 100.0
    a_fit, a_lo, a_hi = ssb.acceptance_curve(n_eval)
    ax_bottom.fill_between(n_eval, a_lo * 100.0, a_hi * 100.0, color=SSB_COLOR, alpha=0.18,
                           linewidth=0, zorder=1)
    ax_bottom.plot(n_eval, a_fit * 100.0, color=SSB_COLOR, linewidth=1.2, zorder=2)
    ax_bottom.errorbar(n_data, acc, yerr=[acc - acc_bounds[:, 0], acc_bounds[:, 1] - acc],
                       fmt=SSB_MARKER, color=SSB_COLOR, markersize=3.0, capsize=0, zorder=3)


def plot_slerb_panel(
    ax_top: plt.Axes,
    ax_bottom: plt.Axes,
    slerb: SLERBResult,
) -> None:
    """Plot SLERB conditional error and acceptance vs entangling gates per sequence.

    SLERB points sit at the mean gate count of each sequence length (the inversion Clifford included);
    the curve is the fitted flip-plus-leak probability with its 68 % bootstrap band.
    """
    n_data = np.array([c.mean_gates for c in slerb.cells], dtype=float)
    err = np.array([c.error_rate * 100.0 for c in slerb.cells])
    bounds = np.array([c.error_interval for c in slerb.cells]) * 100.0

    style_ed = LOGICAL_STYLES["error_detected"]
    color_ed = style_ed["color"]
    ax_top.fill_between(slerb.curve_gates, slerb.curve_lower * 100.0, slerb.curve_upper * 100.0,
                        color=color_ed, alpha=0.18, linewidth=0, zorder=1)
    ax_top.plot(slerb.curve_gates, slerb.curve * 100.0, color=color_ed, linestyle=style_ed["linestyle"],
                linewidth=1.1, zorder=2)
    ax_top.errorbar(n_data, err, yerr=[err - bounds[:, 0], bounds[:, 1] - err], fmt=style_ed["marker"],
                    color=color_ed, markerfacecolor="white", markeredgecolor=color_ed,
                    markeredgewidth=ERROR_DETECTED_EDGE_WIDTH, markersize=3.5, capsize=0, zorder=3)
    ax_top.set_ylabel("Conditional error")
    ax_top.set_ylim(0.0, 0.88)
    ax_top.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_top.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100.0, decimals=1))
    ax_top.tick_params(labelbottom=False)
    style_data_axes(ax_top)

    acc = np.array([c.acceptance_rate * 100.0 for c in slerb.cells])
    acc_bounds = np.array([c.acceptance_interval for c in slerb.cells]) * 100.0
    ax_bottom.fill_between(slerb.curve_gates, slerb.acceptance_lower * 100.0, slerb.acceptance_upper * 100.0,
                           color=color_ed, alpha=0.18, linewidth=0, zorder=1)
    ax_bottom.plot(slerb.curve_gates, slerb.acceptance_curve(slerb.curve_gates) * 100.0, color=color_ed,
                   linewidth=1.2, zorder=2)
    ax_bottom.errorbar(n_data, acc, yerr=[acc - acc_bounds[:, 0], acc_bounds[:, 1] - acc],
                       fmt=style_ed["marker"], color=color_ed, markersize=3.0, capsize=0, zorder=3)
    ax_bottom.set_xlabel("Number of gates $n$")
    ax_bottom.set_ylabel("Accepted")
    ax_bottom.set_xlim(0.0, 13.9)
    ax_bottom.set_xticks([0, 4, 8, 12])
    ax_bottom.set_ylim(15.0, 104.0)
    ax_bottom.set_yticks([20, 60, 100])
    ax_bottom.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100.0, decimals=0))
    style_data_axes(ax_bottom)


def rb_error_label(name: str, value: float, lower: float, upper: float) -> str:
    """Per-gate error in units of 10^-4, with a conservative symmetric 1σ error."""
    uncertainty = max(value - lower, upper - value)
    return rf"{name} ${value * 1e4:.2f}({uncertainty * 1e6:.0f})\times10^{{-4}}$"


def draw_randomized_benchmarking(ax_b_top, ax_b_bot, *, ssb_axes, save=True):
    """Shared SLERB/SSB panel, displayed in Figure 1."""
    slerb_result = analyze_slerb()
    if save: save_slerb_results(slerb_result)
    print(f"SLERB error per gate: {slerb_result.fit.eps_2q * 1e4:.2f} x 10^-4, 68 % "
          f"[{slerb_result.fit.eps_2q_interval[0] * 1e4:.2f}, {slerb_result.fit.eps_2q_interval[1] * 1e4:.2f}] x 10^-4")
    # SSB pool of 69 blocks (see ssb.SSB_POOLS), quoted with the two-offset estimator.
    ssb_result = analyze_ssb(pool=FIG2_POOL)
    if save: save_ssb_results(ssb_result, label=f"{FIG2_POOL}: SSB pool of 69 blocks, two-offset estimator")
    print(f"SSB error per gate: ({ssb_result.error_per_gate * 1e4:.2f} "
          f"+{ssb_result.error_plus * 1e4:.2f} -{ssb_result.error_minus * 1e4:.2f}) x 10^-4")

    ssb_sigma = quoted_fit(FIG2_POOL)["sigma"]
    plot_slerb_panel(ax_b_top, ax_b_bot, slerb_result)
    right_top, right_bot = ssb_axes
    benchmark_xlim = ax_b_bot.get_xlim()
    ssb_xlim = (0.0, max(c.n_gates for c in ssb_result.cells) + 1.5)  # the SSB blocks reach 18 gates
    plot_ssb_series(right_top, right_bot, ssb_result, np.linspace(*ssb_xlim, 400))
    right_top.set(ylim=(0,.38), yticks=[0,.1,.2,.3], xlim=ssb_xlim)
    ax_b_top.set(ylim=(0,.38), yticks=[0,.1,.2,.3], xlim=benchmark_xlim)
    right_top.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=1))
    right_top.tick_params(labelbottom=False)
    right_bot.set(ylim=(15,104), yticks=[20,60,100], xlim=ssb_xlim, xticks=[0,6,12,18], xlabel="Number of gates $n$")
    right_bot.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    style_data_axes(right_top); style_data_axes(right_bot)
    ax_b_bot.set_xticks([0,6,12])
    ax_b_top.set_title("SLERB (including 1Q errors)", fontsize=6.3, pad=4)
    right_top.set_title("SSB (reduced 1Q sensitivity)", fontsize=6.3, pad=4)
    rb_handles = [
        Line2D([], [], color=LOGICAL_STYLES["error_detected"]["color"], linestyle="--", linewidth=1.0,
               marker=LOGICAL_STYLES["error_detected"]["marker"], markersize=3.2, markerfacecolor="white",
               markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
               label=rb_error_label("SLERB", slerb_result.fit.eps_2q,
                                    *slerb_result.fit.eps_2q_interval)),
        Line2D([], [], color=SSB_COLOR, linestyle="--", linewidth=1.0, marker=SSB_MARKER, markersize=3.0,
               markerfacecolor="white", markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
               # quoted uncertainty: the observed-information error of the two-offset estimator
               label=rb_error_label("SSB", ssb_result.error_per_gate, ssb_result.error_per_gate - ssb_sigma,
                                    ssb_result.error_per_gate + ssb_sigma)),
    ]
    for ax, handles in ((ax_b_top, [rb_handles[0]]), (ssb_axes[0], [rb_handles[1]])):
        label = handles[0].get_label().split(' ', 1)[1]
        annotation = 'Error per gate '+r'$\mathbf{'+label.strip('$')+'}$'
        ax.text(.04, .95, annotation, transform=ax.transAxes, ha='left', va='top', fontsize=5.6)
    ax_b_top.figure.align_ylabels([ax_b_top, ax_b_bot])

    return slerb_result, ssb_result


def build_figure(
    raw_parity_rid: int = RAW_GATE_PARITY_RID,
    ed_pop_rid: int = ED_GATE_POP_RID,
    ed_parity_rids: Tuple[int, ...] = ED_GATE_PARITY_RIDS,
    save: bool = True,
    output_dir: Optional[Path] = None,
    n_boot: int = 1000,
) -> Tuple[plt.Figure, LogicalGateFidelityResult, KickSweepResult]:
    """Build the publication-quality main text figure for the logical entangling gate.

    Layout:
      (a, b, c) performance above (d) pulse sequence and (e) recovery.

    Parameters:
        raw_parity_rid: Parity scan without erasure conversion (default: 107616).
        ed_pop_rid: Error-detected populations at the fitted gate time (default: 112971).
        ed_parity_rids: Error-detected parity scans, pooled (default: 112965, 112968).
        save: Whether to save figures to exports/main/.
        output_dir: Optional custom export directory.
        n_boot: Bootstrap resamples for the fidelities and the kick model.

    Returns:
        Tuple of (fig, ed_fidelity, kick_sweep_result).
    """
    apply_style()

    # 1. Load experimental runs for top row
    raw_par_run = load_experiment(raw_parity_rid, figure_id=FIGURE_ID)

    ed_pop_run = load_experiment(ed_pop_rid, figure_id=FIGURE_ID)
    ed_par_runs = [load_experiment(rid, figure_id=FIGURE_ID) for rid in ed_parity_rids]

    # Joint MLE of the error-detected Bell state
    ed_fidelity = fit_direct_logical_gate_fidelity(ed_pop_run, ed_par_runs, n_boot=n_boot, seed=42)

    kick_res = analyze_kick_sweep(figure_id=FIGURE_ID, n_boot=n_boot)
    scan_runs = [load_experiment(rid, figure_id=FIGURE_ID) for rid in SCAN_RIDS]
    kick_mod = analyze_kick_model(
        np.linspace(0.0, KICK_MAX_US, 200), scan_runs, figure_id=FIGURE_ID, n_boot=n_boot
    )

    power_result = analyze_power_sweep(figure_id=FIGURE_ID, n_boot=n_boot)
    power_model = analyze_power_model(np.linspace(0, X_MAX_PERCENT/100, 200), figure_id=FIGURE_ID, n_boot=n_boot)
    # Three measured-performance panels above the sequence and recovery diagrams.
    fig = plt.figure(figsize=(FULL_WIDTH, 3.65))
    column_left = 1.015

    gs_top = fig.add_gridspec(
        1, 3, left=0.065, right=column_left - .025, top=0.850,
        bottom=0.490, wspace=0.40,
        width_ratios=[1.0, .95, 1.12]
    )
    ax_parity = fig.add_subplot(gs_top[0, 0])
    ax_power = fig.add_subplot(gs_top[0, 1])
    ax_kick = fig.add_subplot(gs_top[0, 2])

    ax_seq = fig.add_axes([0.005, 0.025, 0.76 * (column_left - .025),
                           0.360])

    plot_combined_parity_panel(
        ax=ax_parity, raw_run=raw_par_run, ec_run=pool_repeats(*ed_par_runs),
        ec_fit=ed_fidelity.parity_fit(),
    )

    plot_power_sweep_panel(ax_power, power_result, power_model)
    ax_power.set_xlabel("Laser power offset (%)")
    power_inset = draw_power_parity_inset(ax_power, power_result, figure_id=FIGURE_ID)
    fig.power_sweep_result = power_result

    plot_kick_sweep_panel(ax=ax_kick, result=kick_res, model=kick_mod)
    for ax in (ax_power, ax_kick):
        ax.set_ylabel("Logical Bell-state infidelity")
    ax_kick.set_xticks([0, 0.5, 1, 1.5])
    kick_top = ax_kick.child_axes[0]
    kick_top.set_ticks([0, 5, 10, 15, 20])
    kick_top.set_xlabel("Kick duration (µs)", fontsize=6.5)
    ax_kick.set_ylim(-0.02, 0.8)
    # Paired bootstrap crossings retain covariance between raw and corrected curves.
    fig.breakeven = {}
    for key, ax, model, scale in (("power", ax_power, power_model, 100.),
                                  ("kick", ax_kick, kick_mod, kick_res.alpha_per_us)):
        crossing = model.breakeven
        samples = np.asarray(crossing['samples']) * scale
        if key == 'kick':
            samples = np.asarray(crossing['samples']) * np.random.default_rng(281).normal(
                scale, kick_res.alpha_per_us_err, len(samples))
        lower, upper = np.percentile(samples, [15.87,84.13])
        value = crossing['value'] * scale
        ax.axvspan(lower, upper, color=STATE_COLORS[0], alpha=.18, lw=0, zorder=-20)
        ax.axvline(value, color=STATE_COLORS[0], lw=.9, zorder=-19)
        fig.breakeven[key] = dict(value=value, lower=float(lower), upper=float(upper),
                                  n_boot=crossing['n_boot'], n_crossing=crossing['n_crossing'])
    kick_inset = draw_kick_detected_inset(ax_kick, kick_res, kick_mod, [0.20, 0.60, 0.42, 0.33])

    # Align panel letters a, b, and c with the kick duration axis label
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb_kick_xlabel = kick_top.xaxis.get_label().get_window_extent(r).transformed(fig.transFigure.inverted())
    target_y = bb_kick_xlabel.y0

    raw_style = LOGICAL_STYLES["logical"]
    ec_style = LOGICAL_STYLES["error_corrected"]
    ed_style = LOGICAL_STYLES["error_detected"]
    raw_handle = Line2D(
        [], [],
        color=raw_style["color"],
        linestyle=raw_style["linestyle"],
        linewidth=1.0,
        marker=raw_style["marker"],
        markersize=3.2,
        markerfacecolor=raw_style["color"],
        markeredgecolor=raw_style["color"],
        label="Raw",
    )
    ec_handle = Line2D(
        [], [],
        color=ec_style["color"],
        linestyle=ec_style["linestyle"],
        linewidth=1.0,
        marker=ec_style["marker"],
        markersize=3.5,
        markerfacecolor=ec_style["color"],
        markeredgecolor=ec_style["color"],
        label="Error corrected",
    )
    ed_handle = Line2D(
        [], [],
        color=ed_style["color"],
        linestyle=ed_style["linestyle"],
        linewidth=1.0,
        marker=ed_style["marker"],
        markersize=3.5,
        markerfacecolor="white",
        markeredgecolor=ed_style["color"],
        markeredgewidth=ERROR_DETECTED_EDGE_WIDTH,
        label="Error detected",
    )

    mid_x = (0.055 + (column_left - 0.025)) / 2.0
    fig.legend(
        handles=[raw_handle, ec_handle, ed_handle],
        labels=["Raw", "Error corrected", "Error detected"],
        loc="upper center",
        bbox_to_anchor=(mid_x, 0.992),
        ncol=3,
        frameon=False,
        fontsize=6.8,
        columnspacing=1.6,
        handlelength=1.6,
        handletextpad=0.4,
    )

    for ax, label in zip((ax_parity, ax_power, ax_kick), "abc"):
        add_panel_label(fig, label, x=ax.get_position().x0 - 0.035, y=target_y, va="bottom")

    draw_pulse_sequence(ax_seq)
    ax_recovery = fig.add_axes([0.775 * (column_left - .025), 0.035, 0.225 * (column_left - .025), 0.345])
    draw_two_ion_recovery(ax_recovery)
    add_panel_label(fig, "e", x=0.775, y=0.405, va="top")
    add_panel_label(fig, "d", x=0.008, y=0.405, va="top")

    style_figure_text(fig, preserve_colors=ax_recovery.texts)
    color_inset(kick_inset)
    color_power_parity_inset(power_inset)

    # 7. Save exports
    if save:
        export_folder = Path(output_dir) if output_dir is not None else EXPORTS_DIR / "main"
        export_folder.mkdir(parents=True, exist_ok=True)
        pdf_path = export_folder / "fig_logical_entangling_gate.pdf"
        png_path = export_folder / "fig_logical_entangling_gate.png"
        fig.savefig(pdf_path, dpi=600)
        fig.savefig(png_path, dpi=600)
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    return fig, ed_fidelity, kick_res


if __name__ == "__main__":
    build_figure(save=True)
