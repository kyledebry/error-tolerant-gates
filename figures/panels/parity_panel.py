"""Reusable subplot artist for parity scan data, fit curves, and shaded 1-sigma uncertainty bands."""

from typing import Optional
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from config.style import set_pi_ticks
from src.analysis.benchmarking.parity import ParityFitResult
from src.data.ndscan_parser import NDScanRun


def plot_parity_panel(
    ax: plt.Axes,
    run: NDScanRun,
    fit: ParityFitResult,
    color: str,
    show_ylabel: bool = True,
    marker: str = "o",
    phase_shift: float = 0.0,
    markerfacecolor: Optional[str] = None,
    fit_linestyle: str = "-",
    markeredgewidth: float = 0.8,
) -> ParityFitResult:
    """Plot a single parity scan panel (analysis phase in radians) with extended axes, fit curve, and shaded
    1-sigma uncertainty."""
    x = np.asarray(run.analysis_phase_rad, dtype=float)
    y = np.asarray(run.parity, dtype=float)
    y_err = np.asarray(run.parity_err, dtype=float)

    if x is None or y is None:
        raise ValueError(f"Run {run.rid} does not have valid phase and parity data")

    if phase_shift != 0.0:
        period = 2.0 * np.pi
        x = (x + phase_shift) % period
        sort_idx = np.argsort(x)
        x = x[sort_idx]
        y = y[sort_idx]
        y_err = y_err[sort_idx]
        fit = ParityFitResult(
            amplitude=fit.amplitude,
            amplitude_err=fit.amplitude_err,
            frequency=fit.frequency,
            frequency_err=fit.frequency_err,
            phase_offset=fit.phase_offset - fit.frequency * phase_shift,
            phase_offset_err=fit.phase_offset_err,
            baseline=fit.baseline,
            baseline_err=fit.baseline_err,
            in_radians=fit.in_radians,
            cov=fit.cov,
        )

    # 1. Padded axis limits so extremal points and error bars do not overlap the frame
    pad = 0.06 * (2.0 * np.pi)
    x_min_plot = -pad
    x_max_plot = (2.0 * np.pi) + pad

    # Fit curve and 1-sigma uncertainty band extended through padded range
    x_dense, y_dense, y_err_dense = fit.get_dense_curve(
        num_points=400, x_range=(x_min_plot, x_max_plot)
    )

    # 2. Shaded 1-sigma uncertainty band (alpha=0.35, no outline)
    ax.fill_between(
        x_dense,
        y_dense - y_err_dense,
        y_dense + y_err_dense,
        color=color,
        alpha=0.25,
        edgecolor="none",
        linewidth=0,
        zorder=1,
    )

    # 3. Smooth fit curve
    ax.plot(x_dense, y_dense, color=color, linestyle=fit_linestyle, linewidth=1.5, zorder=2)

    # 4. Data points without caps, respecting style file markersize
    ms = float(mpl.rcParams.get("lines.markersize", 3.5))
    ax.errorbar(
        x,
        y,
        yerr=y_err,
        fmt=marker,
        markerfacecolor=markerfacecolor,
        color=color,
        markersize=ms,
        capsize=0.0,
        elinewidth=0.9,
        markeredgewidth=markeredgewidth,
        zorder=3,
    )

    # 5. Axis limits and ticks
    ax.set_xlim(x_min_plot, x_max_plot)
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.grid(True, ls="-", lw=0.4, alpha=0.25)

    set_pi_ticks(ax, axis="x", step=np.pi / 2, max_val=2 * np.pi)

    if show_ylabel:
        ax.set_ylabel("Parity", labelpad=-1.5)

    ax.set_xlabel(r"Analysis phase (rad)", labelpad=2.0)

    return fit
