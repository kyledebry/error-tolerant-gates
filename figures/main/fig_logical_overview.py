"""Figure 1: spin-cat encoding, two-ion randomized benchmarking, and gate mechanism."""

from pathlib import Path
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import FancyArrowPatch
import cmasher as cmr
import numpy as np

from config import DATA_DIR, EXPORTS_DIR
from config.style import (
    FULL_WIDTH,
    SINGLE_COL_WIDTH,
    add_panel_label,
    apply_style,
    style_data_axes,
    style_figure_text,
)
from figures.panels.codeword_bloch_triptych import draw_codeword_bloch_triptych
from figures.panels.energy_levels_displacement import add_energy_levels_displacement
from figures.panels.ideal_phase_space_trajectories import draw_ideal_phase_space
from figures.panels.phase_space_colors import M_VALUES, get_guppy_colors
from figures.main.fig_logical_entangling_gate import draw_randomized_benchmarking

TRAP_IMAGE = DATA_DIR / "images" / "trap_beams_and_ions.png"
BEAM_VECTORS = DATA_DIR / "images" / "overview_beam_vectors.json"


def annotate_vector(ax, start, end, label, arrowstyle, *, label_on_right=False):
    ax.add_patch(FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle=arrowstyle,
        mutation_scale=5, linewidth=.7, color="#252132",
        shrinkA=0, shrinkB=0, zorder=5,
    ))
    right = label_on_right or end[0] > start[0]
    up = end[1] > start[1]
    ax.annotate(
        label, end, xycoords="axes fraction",
        xytext=(1 if right else -1, .5 if up else -.5),
        textcoords="offset points", ha="left" if right else "right",
        va="bottom" if up else "top", fontsize=7, color="black", zorder=6,
    )


def annotate_trap_vectors(ax):
    """Draw camera-projected beam vectors and the field normal to the trap."""
    geometry = json.loads(BEAM_VECTORS.read_text())
    for beam in geometry["beams"]:
        index = beam["beam"]
        for key, symbol, arrowstyle in (
            ("k", r"\vec{k}", "-|>"),
            ("epsilon", r"\vec{\epsilon}", "<->"),
        ):
            start, end = beam[key]
            annotate_vector(ax, start, end, rf"${symbol}_{index}$", arrowstyle)
    start, end = geometry["magnetic_field"]["projected"]
    annotate_vector(ax, start, end, r"$\vec{B}$", "-|>", label_on_right=True)

# Common bottom-panel height; native aspect ratios set the column widths.
BOTTOM_GAP = .22
BOTTOM_ASPECTS = (16/9, (.75*SINGLE_COL_WIDTH)/2.7, 23/15)
BOTTOM_HEIGHT = (.96*FULL_WIDTH - 2*BOTTOM_GAP) / sum(BOTTOM_ASPECTS)
BOTTOM_WIDTHS = tuple(BOTTOM_HEIGHT*ratio for ratio in BOTTOM_ASPECTS)
COLORBAR_SPACE = .34
FIGURE_HEIGHT = BOTTOM_HEIGHT + 2.45 + COLORBAR_SPACE

# Align the panel letters by row; the image keeps its native aspect.
TOP_BASE = BOTTOM_HEIGHT + .33 + COLORBAR_SPACE
PANEL_BOUNDS = {
    "a": (0.02, (TOP_BASE - .23) / FIGURE_HEIGHT, 0.49, 2.10 / FIGURE_HEIGHT),
    "b": (0.545, TOP_BASE / FIGURE_HEIGHT, 0.445, 1.87 / FIGURE_HEIGHT),
    "c": (0.02, (.12 + COLORBAR_SPACE) / FIGURE_HEIGHT, BOTTOM_WIDTHS[0]/FULL_WIDTH, BOTTOM_HEIGHT/FIGURE_HEIGHT),
    "d": (.02 + (BOTTOM_WIDTHS[0] + BOTTOM_GAP)/FULL_WIDTH, (.12 + COLORBAR_SPACE)/FIGURE_HEIGHT,
          BOTTOM_WIDTHS[1]/FULL_WIDTH, BOTTOM_HEIGHT/FIGURE_HEIGHT),
    "e": (.02 + (sum(BOTTOM_WIDTHS[:2]) + 2*BOTTOM_GAP)/FULL_WIDTH, (.12 + COLORBAR_SPACE)/FIGURE_HEIGHT,
          BOTTOM_WIDTHS[2]/FULL_WIDTH, BOTTOM_HEIGHT/FIGURE_HEIGHT),
}


def _inside_b(box):
    left, bottom, _, _ = PANEL_BOUNDS["b"]
    x, y, w, h = box
    return (left + x / FULL_WIDTH, bottom + y / FIGURE_HEIGHT, w / FULL_WIDTH, h / FIGURE_HEIGHT)


def add_mechanism_colorbars(fig):
    """Match the visible fringe hues and the eleven trajectory colors."""
    # The volume render blends colors along each camera ray. Match the red
    # and blue fringes near the ions while retaining Guppy's violet midpoint.
    stokes = np.linspace(-1, 1, cmr.guppy.N)
    rendered_hues = np.interp(stokes, [-1, 0, 1], [.30, .50, .84])
    stokes_rgb = cmr.guppy(rendered_hues)[:, :3]
    # Median RGB of the saturated fringes near the ions in trap_beams_and_ions.png.
    # These display colors include the emission and volume compositing.
    fringe_rgb = np.array([[252, 61, 147], [100, 182, 255]]) / 255
    endpoint_correction = fringe_rgb - stokes_rgb[[0, -1]]
    weights = np.maximum(np.column_stack((-stokes, stokes)), 0)
    stokes_cmap = ListedColormap(np.clip(stokes_rgb + weights @ endpoint_correction, 0, 1))
    colors = get_guppy_colors(M_VALUES)
    spin_cmap = ListedColormap([colors[m] for m in M_VALUES])
    scales = (
        ("c", stokes_cmap, Normalize(-1, 1), [-1, 0, 1],
         [r"$-1\;(\sigma^-)$", "$0$", r"$+1\;(\sigma^+)$"],
         r"Normalized Stokes parameter $s_3$"),
        ("e", spin_cmap, BoundaryNorm(np.arange(-5.5, 6.5), len(M_VALUES)),
         [-5, 0, 5], ["$-5$", "$0$", "$+5$"], r"$\Delta M$"),
    )
    for panel, cmap, norm, ticks, labels, title in scales:
        left, _, width, _ = PANEL_BOUNDS[panel]
        colorbar_bottom = .43 if panel == "e" else .18
        cax = fig.add_axes((left + .19*width, colorbar_bottom/FIGURE_HEIGHT,
                            .62*width, .06/FIGURE_HEIGHT),
                           label=f"overview_{panel}_colorbar")
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          orientation="horizontal", ticks=ticks)
        cb.set_ticklabels(labels)
        cb.ax.set_title(title, fontsize=7, pad=3)
        cb.ax.minorticks_off()
        cb.ax.tick_params(axis="x", top=False, bottom=True, labeltop=False,
                          labelbottom=True, length=0, pad=1.5, labelsize=6)
        if panel == "e":
            cax.vlines(norm.boundaries[1:-1], 0, 1, colors="black",
                       lw=.5, zorder=10)
        cb.outline.set_edgecolor("black")
        cb.outline.set_linewidth(.8)


def build_figure(save=True, output_dir=None, *, trap_image=TRAP_IMAGE):
    """Return (figure, panel axes); export a 510-pt-wide composed Figure 1."""
    apply_style()
    fig = plt.figure(figsize=(FULL_WIDTH, FIGURE_HEIGHT))
    axes = {}
    for label, bounds in PANEL_BOUNDS.items():
        ax = fig.add_axes(bounds, label=f"overview_{label}")
        ax.set_axis_off()
        axes[label] = ax
        add_panel_label(fig, label, x=bounds[0],
                        y=bounds[1] + bounds[3] + 0.04 / FIGURE_HEIGHT)

    draw_codeword_bloch_triptych(axes["a"])
    a_bounds = axes["a"].get_position(original=True)
    axes["a"].set_position((a_bounds.x0, a_bounds.y0 + .15/FIGURE_HEIGHT,
                            a_bounds.width, a_bounds.height))
    # Two benchmarking columns, each with conditional error above acceptance.
    for col, x in (("ssb", .30), ("slerb", 1.74)):
        axes[col+"_top"] = fig.add_axes(_inside_b((x, .83, 1.30, .98)), label="overview_b_"+col)
        axes[col+"_bottom"] = fig.add_axes(_inside_b((x, .24, 1.30, .50)), label="overview_b_"+col+"_accepted", sharex=axes[col+"_top"])
    draw_randomized_benchmarking(axes["slerb_top"], axes["slerb_bottom"],
                                ssb_axes=(axes["ssb_top"], axes["ssb_bottom"]), save=save)
    for row in ("top", "bottom"):
        axes["slerb_"+row].sharey(axes["ssb_"+row])
        axes["slerb_"+row].tick_params(labelleft=False)
        axes["slerb_"+row].set_ylabel("")
    axes["ssb_top"].set_ylabel("Conditional error")
    axes["ssb_bottom"].set_ylabel("Accepted")
    benchmark_left = axes["ssb_top"].get_position().x0
    benchmark_right = axes["slerb_top"].get_position().x1
    fig.text((benchmark_left+benchmark_right)/2,
             PANEL_BOUNDS["b"][1]+PANEL_BOUNDS["b"][3]+.11/FIGURE_HEIGHT,
             "Error-detected entangling gate randomized benchmarking", ha="center", va="bottom", fontsize=7)
    axes["c"].imshow(plt.imread(Path(trap_image)))
    axes["c"].set_anchor("C")
    annotate_trap_vectors(axes["c"])
    ax_levels, ax_displacement = add_energy_levels_displacement(
        fig, PANEL_BOUNDS["d"], style_scale=.82
    )
    # Keep the diagram's top and plot's bottom fixed. Split the space released
    # by shortening the plot equally between the diagram and their gap.
    diagram_extension = .10 / FIGURE_HEIGHT
    plot_extension = .32 / FIGURE_HEIGHT
    level_bounds = ax_levels.get_position()
    plot_bounds = ax_displacement.get_position()
    plot_height = plot_bounds.height + plot_extension - diagram_extension
    freed_height = .25 * plot_height
    diagram_extension += freed_height / 2
    ax_levels.set_position((level_bounds.x0, level_bounds.y0 - diagram_extension,
                            level_bounds.width, level_bounds.height + diagram_extension))
    ax_displacement.set_position((plot_bounds.x0, plot_bounds.y0 - plot_extension,
                                  plot_bounds.width, plot_height - freed_height))
    style_data_axes(ax_displacement)
    draw_ideal_phase_space(axes["e"])
    add_mechanism_colorbars(fig)
    polarization_labels = [text for text in ax_levels.texts
                           if text.get_gid() in {"sigma-plus-label", "sigma-minus-label"}]
    phase_labels = [text for text in axes["e"].texts if text.get_gid() == "phase-space-M-label"]
    style_figure_text(fig, preserve_colors=polarization_labels+phase_labels)

    if save:
        folder = Path(output_dir) if output_dir is not None else EXPORTS_DIR / "main"
        folder.mkdir(parents=True, exist_ok=True)
        stem = "fig_logical_overview"
        # Keep the exact manuscript canvas dimensions rather than tight-crop.
        with plt.rc_context({"savefig.bbox": None, "svg.fonttype": "none"}):
            for suffix in ("pdf", "svg", "png"):
                path = folder / f"{stem}.{suffix}"
                fig.savefig(path, dpi=600, facecolor="white")
                if suffix == "svg":
                    path.write_text("\n".join(line.rstrip() for line in
                                               path.read_text().splitlines()) + "\n")
                print(f"Exported: {path}")
    return fig, axes


if __name__ == "__main__":
    build_figure()
