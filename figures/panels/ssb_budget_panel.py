"""Per-gate SSB error budget in the layout of the Bell-state budget panel.

Every row carries up to two markers: the raw value (probability that the mechanism takes the
trial out of the code space or flips the logical state) and the error-detected value (what
survives the erasure checks). A tinted band joins the two. Values below the display floor are
drawn as left-pointing triangles at the floor; upper bounds as a bar with a left arrow.

The caller passes the budget (``build_ssb_budget``); no model is run here. The caller owns the
figure style and the panel tag. Allow about 88 pt for the row labels left of the axis and 16 pt above
it for the legend.
"""


from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import numpy as np

from config.style import ERROR_DETECTED_EDGE_WIDTH, LOGICAL_STYLES

DISPLAY_FLOOR = 1e-10
STAGES = ("raw", "detected")
STAGE_STYLE = {
    "raw": dict(color=LOGICAL_STYLES["logical"]["color"],
                marker=LOGICAL_STYLES["logical"]["marker"], size=4.2, label="Raw"),
    "detected": dict(color=LOGICAL_STYLES["error_detected"]["color"],
                     marker=LOGICAL_STYLES["error_detected"]["marker"], size=3.3,
                     label="Error detected"),
}
_BAND_HEIGHT_PT = 2.6


def _tint(color, strength=0.35):
    """Opaque light version of a stage colour (grid lines stay hidden behind bands)."""
    return tuple(1 - strength * (1 - np.asarray(mcolors.to_rgb(color))))


def layout_rows(result):
    """Vertical positions: benchmark and sum on top, then one block per group with a heading."""
    rows = [(0.0, result["benchmark"]), (1.2, result["prediction"])]
    headings, y = [], 2.8
    for group in result["groups"]:
        members = [row for row in result["components"] if row["group"] == group["key"]]
        if not members:
            continue
        headings.append((y, group["title"]))
        rows.extend((y + 1 + i, row) for i, row in enumerate(members))
        y += len(members) + 1.8
    return rows, headings


def draw_ssb_budget_panel(ax, result, *, label_size=6.1, label_linespacing=1.0):
    """Draw the benchmark, the summed prediction and all allocation rows on ``ax``."""
    rows, headings = layout_rows(result)
    ax.set_xscale("log")
    ax.set_xlim(DISPLAY_FLOOR / 3, 0.4)
    ax.set_ylim(rows[-1][0] + 0.65, -0.7)
    ax.xaxis.set_major_locator(ticker.FixedLocator(10.0 ** np.arange(-10, 0)))
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(
        [r"$\leq 10^{-10}$"]
        + [rf"$10^{{{power}}}$" if power in (-7, -4, -1) else "" for power in range(-9, 0)]))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(axis="x", labelsize=6, pad=2, length=2.5, width=0.6, direction="in")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([row["label"] for _, row in rows], fontsize=label_size,
                       linespacing=label_linespacing)
    ax.set_xlabel("Error per gate", fontsize=6.5, labelpad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="major", color="0.65", alpha=0.45, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    for y, title in headings:
        ax.axhline(y - 0.55, color="0.8", lw=0.6)
        ax.text(-0.03, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=label_size + 0.1, fontweight="bold")

    row_points = (ax.get_window_extent().height * 72 / ax.figure.dpi
                  / abs(np.diff(ax.get_ylim())[0]))
    band_height = _BAND_HEIGHT_PT / row_points

    def shifted(x, points):
        """x moved right by ``points`` on the display (log) axis."""
        px = ax.transData.transform((x, 0))[0] + points * ax.figure.dpi / 72
        return ax.transData.inverted().transform((px, 0))[0]

    for y, row in rows:
        stages = {name: row[name] for name in STAGES}
        position = {name: None if stage is None else max(stage["value"], DISPLAY_FLOOR)
                    for name, stage in stages.items()}
        raw_x, detected_x = position["raw"], position["detected"]
        if raw_x is not None and detected_x is not None and raw_x != detected_x:
            below_floor = stages["detected"]["value"] < DISPLAY_FLOOR
            start = shifted(detected_x, STAGE_STYLE["detected"]["size"] / 2) if below_floor \
                else detected_x
            ax.add_patch(Rectangle((min(start, raw_x), y - band_height / 2), abs(raw_x - start),
                                   band_height, facecolor=_tint(STAGE_STYLE["detected"]["color"]),
                                   edgecolor="none", linewidth=0, zorder=2.2))
        for index, name in enumerate(STAGES):
            stage, x, style = stages[name], position[name], STAGE_STYLE[name]
            if stage is None:
                continue
            value = stage["value"]
            upper_bound = stage["kind"] == "upper_bound"
            xerr = None
            if upper_bound:
                xerr = np.array([[0.75 * x], [0.0]])
            elif stage["low"] is not None and value >= DISPLAY_FLOOR:
                xerr = np.array([[min(value - stage["low"], max(0.0, x - DISPLAY_FLOOR))],
                                 [stage["high"] - value]])
                xerr = np.clip(xerr, 0.0, None)
            marker = "|" if upper_bound else "<" if value < DISPLAY_FLOOR else style["marker"]
            hollow = name == "detected"
            artists = ax.errorbar(x, y, xerr=xerr, fmt=marker, color=style["color"],
                        markersize=style["size"],
                        markerfacecolor="white" if hollow else style["color"],
                        markeredgewidth=ERROR_DETECTED_EDGE_WIDTH if hollow else 0.6,
                        elinewidth=0.7, xuplims=upper_bound,
                        zorder=3 + index)
            # Both markers clear all error bars; detected bars clear raw bars.
            artists.lines[0].set_zorder(5 + index)

    handles = [
        Line2D([], [], marker=STAGE_STYLE[name]["marker"], linestyle="none",
               color=STAGE_STYLE[name]["color"], markersize=STAGE_STYLE[name]["size"],
               markerfacecolor="white" if name == "detected" else STAGE_STYLE[name]["color"],
               markeredgewidth=ERROR_DETECTED_EDGE_WIDTH if name == "detected" else None,
               label=STAGE_STYLE[name]["label"])
        for name in ("detected", "raw")
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.018), ncol=2,
              frameon=False, borderaxespad=0, columnspacing=1.6, handlelength=0.7,
              handletextpad=0.4, fontsize=6.2)
    return ax
