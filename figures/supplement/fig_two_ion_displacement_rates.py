"""Supplementary figure: Two-ion displacement rates and effective beam projection.

Analyzes experimental two-ion displacement rates for axial center-of-mass (COM) and Stretch
modes under a state-dependent force (SDF) across trap secular frequencies.
Fits a simultaneous non-linear least squares model to extract the effective Raman beam
wavelength projection lambda_eff and marks nodes of each mode with vertical lines.
"""

from pathlib import Path
import sys
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
import numpy as np

from config import EXPORTS_DIR
from config.style import COLORS, SINGLE_COL_WIDTH, apply_style, style_data_axes, style_figure_text
from src.analysis.calibrations.two_ion_displacement import (
    DisplacementFitResult,
    d_um_to_f_mhz,
    f_mhz_to_d_um,
    fit_two_ion_displacement,
    save_displacement_results,
)


def build_figure(
    save: bool = True,
    output_dir: Optional[Path] = None,
    figsize: Tuple[float, float] = (SINGLE_COL_WIDTH, 2.55),
) -> Tuple[plt.Figure, plt.Axes, DisplacementFitResult]:
    """Build and export the two-ion displacement rates supplementary figure.

    Parameters:
        save: Whether to save figure exports (.pdf and .png).
        output_dir: Optional custom export directory.
        figsize: Figure dimensions in inches (default: single column width x 2.55 in).

    Returns:
        Tuple of (matplotlib Figure, matplotlib Axes, DisplacementFitResult).
    """
    apply_style()

    # Fit experimental data
    f_min, f_max = 1.58, 2.14
    res = fit_two_ion_displacement(f_node_range=(f_min * 1e6, f_max * 1e6))

    fig, ax = plt.subplots(figsize=figsize)

    c_com = COLORS["blue"]
    c_str = COLORS["purple"]

    # Theoretical fit curves
    f_dense_mhz = np.linspace(f_min, f_max, 600)
    com_fit_rate = res.eval_com(f_dense_mhz)
    str_fit_rate = res.eval_stretch(f_dense_mhz)

    # 1. Vertical lines at nodes of each mode
    for f_node_str in res.str_nodes_mhz:
        ax.axvline(
            f_node_str,
            color=c_str,
            linestyle=":",
            linewidth=0.9,
            alpha=0.85,
            zorder=1,
        )
    for f_node_com in res.com_nodes_mhz:
        ax.axvline(
            f_node_com,
            color=c_com,
            linestyle=":",
            linewidth=0.9,
            alpha=0.85,
            zorder=1,
        )

    # 2. Continuous theoretical model fit lines
    h_com_fit, = ax.plot(
        f_dense_mhz,
        com_fit_rate / 1e3,
        color=c_com,
        linewidth=1.2,
        zorder=3,
    )
    h_str_fit, = ax.plot(
        f_dense_mhz,
        str_fit_rate / 1e3,
        color=c_str,
        linestyle="--",
        linewidth=1.2,
        zorder=3,
    )

    # 3. Discrete experimental data points with error bars; rates consistent with zero are
    # drawn as 95 % upper limits (bar at the limit, arrow pointing down).
    def plot_mode(rate, err, upper, fmt, color):
        fitted = np.isfinite(err)
        handle = ax.errorbar(
            res.f_com_mhz[fitted],
            rate[fitted] / 1e3,
            yerr=err[fitted] / 1e3,
            fmt=fmt,
            color=color,
            markersize=3.5,
            elinewidth=0.8,
            capsize=2.0,
            zorder=4,
        )
        for f, u in zip(res.f_com_mhz, upper):
            if np.isfinite(u):
                ax.plot([f - 0.006, f + 0.006], [u / 1e3, u / 1e3], color=color, linewidth=1.0, zorder=4)
                ax.annotate(
                    "",
                    xy=(f, u / 1e3 - 10.0),
                    xytext=(f, u / 1e3),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=0.8,
                                    mutation_scale=6, shrinkA=0, shrinkB=0),
                    zorder=4,
                )
        return handle

    h_com_pts = plot_mode(res.com_rate, res.com_err, res.com_upper, "o", c_com)
    h_str_pts = plot_mode(res.str_rate, res.str_err, res.str_upper, "s", c_str)

    # 4. Combined legend for discrete points and fit lines
    ax.legend(
        [(h_com_pts[0], h_com_fit), (h_str_pts[0], h_str_fit)],
        ["COM mode", "Stretch mode"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="upper right",
    )

    # 5. Primary axes labels and bounds
    ax.set_xlabel("COM frequency (MHz)")
    ax.set_ylabel(r"Displacement rate ($10^3\text{ s}^{-1}$)")
    ax.set_xlim(f_min, f_max)
    ax.set_ylim(-8.0, 255.0)

    # Disable top ticks on primary axis so they don't clash with secondary distance axis
    style_data_axes(ax, top=False)

    # 6. Secondary top x-axis for inter-ion separation d
    secax = ax.secondary_xaxis("top", functions=(f_mhz_to_d_um, d_um_to_f_mhz))
    secax.set_xlabel("Inter-ion distance (µm)", labelpad=4)

    style_figure_text(fig)
    fig.tight_layout(pad=0.35)

    # Console reporting
    print("=" * 70)
    print("TWO-ION DISPLACEMENT RATE FIT RESULTS")
    print("=" * 70)
    print(f"Displacement amplitude A:  {res.A:.1f} ± {res.A_err:.1f} s^-1")
    print(f"Effective wavelength:     {res.lambda_eff * 1e9:.3f} ± {res.lambda_eff_err * 1e9:.3f} nm")
    print(f"Nominal wavelength:       {res.lambda_nom * 1e9:.3f} nm")
    print(f"Wavelength ratio:         {res.lambda_ratio:.4f} ± {res.lambda_ratio_err:.4f}")
    print(f"COM node frequencies:     {[f'{f:.4f} MHz' for f in res.com_nodes_mhz]}")
    print(f"Stretch node frequencies: {[f'{f:.4f} MHz' for f in res.str_nodes_mhz]}")
    print("=" * 70)

    # Exporting
    if save:
        folder = Path(output_dir) if output_dir is not None else EXPORTS_DIR / "supplement"
        folder.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            out_file = folder / f"fig_two_ion_displacement_rates.{extension}"
            with plt.rc_context({"savefig.bbox": None}):
                fig.savefig(out_file, dpi=600)
            print(f"Exported: {out_file}")

        json_path = (folder / "two_ion_displacement_results.json") if output_dir is not None else None
        saved_json = save_displacement_results(res, output_path=json_path)
        print(f"Saved results to: {saved_json}")

    return fig, ax, res


if __name__ == "__main__":
    build_figure()
