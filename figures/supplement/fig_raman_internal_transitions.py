"""Supplementary figure: single-ion Raman spectroscopy.

Theory/experiment maps with resonance annotations, one column per initial
state. The figure is unlettered.
"""

from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from config import EXPORTS_DIR
from config.style import SINGLE_COL_WIDTH, apply_style, style_data_axes, style_figure_text
from src.analysis.calibrations.raman_internal_transitions import (
    DEFAULT_NBAR,
    DEFAULT_RID_M52,
    DEFAULT_RID_P12,
    RamanInternalTransitionsModel,
    load_raman_scan_data,
)

FIGURE_ID = "supplement.fig_raman_internal_transitions"


def plot_raman_transitions(axes: np.ndarray, cax: plt.Axes) -> None:
    """Raman internal transitions, theory (top) vs experiment (bottom)."""
    import cmasher as cmr

    fig_id = FIGURE_ID
    cases = (
        (-2.5, DEFAULT_RID_M52, r"$|{-5/2}\rangle$"),
        (0.5, DEFAULT_RID_P12, r"$|{+1/2}\rangle$"),
    )
    beats = {
        -2.5: np.linspace(11.5e6, 16.5e6, 201),
        0.5: np.linspace(11.3e6, 16.3e6, 201),
    }
    times = np.linspace(0.0, 10.0e-6, 101)

    def extent(x, y):
        dx = (x[1] - x[0]) if len(x) > 1 else 0.05
        dy = (y[1] - y[0]) if len(y) > 1 else 0.5
        return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]

    im = None
    for col, (m0, rid, ket) in enumerate(cases):
        model = RamanInternalTransitionsModel(initial_m=m0, nmax=40, nbar=DEFAULT_NBAR)
        sim = model.compute_scan(beats[m0], times)
        data = load_raman_scan_data(rid=rid, figure_id=fig_id)

        if m0 < 0:
            c_m52 = 2.0 * model.fz - 6.0 * model.kappa
            two_step = 2.0 * model.fz - 2.0 * model.kappa
            # (frequency, label); labels are drawn slanted above the theory map.
            # σ± Raman couples Δm = ±2: the carrier at 2fz − 6κ is −5/2 → −1/2; the
            # second-order (two-photon, Δm = 4) carrier at 2fz − 2κ is −5/2 → +3/2.
            res_labels = [
                (c_m52 - model.ftrap, r"RSB $\to |{-1/2}\rangle$"),
                (two_step, r"Carrier $\to |{+3/2}\rangle$", -0.25),
                (c_m52, r"Carrier $\to |{-1/2}\rangle$"),
                (c_m52 + model.ftrap, r"BSB $\to |{-1/2}\rangle$"),
            ]
        else:
            up = 2.0 * model.fz + 6.0 * model.kappa    # transition to +5/2
            dn = 2.0 * model.fz - 2.0 * model.kappa    # transition to −3/2
            res_labels = [
                (dn - model.ftrap, r"RSB $\to |{-3/2}\rangle$"),
                (up, r"Carrier $\to |{+5/2}\rangle$"),
                (dn, r"Carrier $\to |{-3/2}\rangle$"),
                (up + model.ftrap, r"BSB $\to |{+5/2}\rangle$"),
                (dn + model.ftrap, r"BSB $\to |{-3/2}\rangle$"),
            ]

        for row, (img, ext, name) in enumerate(
            (
                (sim.T, extent(beats[m0] / 1e6, times * 1e6), "Theory"),
                (
                    data.p_survival,
                    extent(data.detuning_mhz, data.pulse_time_us),
                    "Experiment",
                ),
            )
        ):
            ax = axes[row, col]
            im = ax.imshow(
                img,
                origin="lower",
                aspect="auto",
                extent=ext,
                cmap=cmr.voltage,
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            for f, lbl, *offset in res_labels:
                f_mhz = f / 1e6
                x_lbl = f_mhz + (offset[0] if offset else 0.0)  # label anchor (MHz), nudged for close lines
                ax.axvline(f_mhz, color="white", linestyle=(0, (3.0, 2.0)), linewidth=1.0, alpha=0.85)
                if row == 0:  # theory row: slanted label above the map, tied to its line by a tick
                    ax.plot([f_mhz, x_lbl], [1.0, 1.035], transform=ax.get_xaxis_transform(),
                            color="black", lw=0.6, clip_on=False)
                    ax.text(x_lbl, 1.05, lbl, transform=ax.get_xaxis_transform(), rotation=55,
                            rotation_mode="anchor", ha="left", va="center", fontsize=6,
                            color="black")

            ax.text(
                0.03,
                0.96 if row == 1 else 0.20,
                f"{ket} {name}",
                transform=ax.transAxes,
                fontsize=6.5,
                va="top" if row == 1 else "bottom",
                ha="left",
                bbox=dict(
                    boxstyle="round,pad=0.15",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.85,
                ),
            )

    # Set individual xlim for columns to prevent cut-off of the lower resonance in the +1/2 scan
    for r in range(2):
        axes[r, 0].set_xlim(11.5, 16.5)
        axes[r, 1].set_xlim(11.2, 16.3)
        axes[r, 0].set_ylim(0.0, 10.0)
        axes[r, 1].set_ylim(0.0, 10.0)
        axes[r, 0].set_yticks([0, 5, 10])
        axes[r, 1].set_yticks([0, 5, 10])

    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    axes[1, 0].set_xlabel("Raman beat frequency (MHz)")
    axes[1, 1].set_xlabel("Raman beat frequency (MHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Pulse duration (µs)")
    cb = plt.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1.0])
    cb.set_label("Survival probability")



def build_figure(
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """Build and export the former Methods spectroscopy panel on its own."""
    apply_style()
    fig = plt.figure(figsize=(SINGLE_COL_WIDTH, 3.1))
    heat_top, heat_bottom = 0.78, 0.115
    gs = fig.add_gridspec(
        2, 2, left=0.09, right=0.845, top=heat_top, bottom=heat_bottom,
        hspace=0.07, wspace=0.05,
    )
    axes = np.empty((2, 2), dtype=object)
    for row in range(2):
        for col in range(2):
            axes[row, col] = fig.add_subplot(
                gs[row, col],
                sharex=axes[0, col] if row else None,
                sharey=axes[0, 0] if (row, col) != (0, 0) else None,
            )
    cax = fig.add_axes([0.875, heat_bottom, 0.020, heat_top - heat_bottom])
    plot_raman_transitions(axes, cax)
    for ax in axes.flat:
        style_data_axes(ax)
    axes[1, 0].set_xlabel("")
    axes[1, 1].set_xlabel("")
    fig.supxlabel("Raman beat frequency (MHz)", y=0.014, fontsize=7)
    style_figure_text(fig)

    if save:
        export_folder = Path(output_dir or (EXPORTS_DIR / "supplement"))
        export_folder.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "png"):
            path = export_folder / f"fig_raman_internal_transitions.{suffix}"
            with plt.rc_context({"savefig.bbox": None}):
                fig.savefig(path, dpi=600)
            print(f"Exported: {path}")
    return fig


if __name__ == "__main__":
    build_figure()
