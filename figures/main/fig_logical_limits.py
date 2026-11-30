"""Figure 4: measured error budget, logical circuit and proposed LQCCD (logical quantum charge-coupled device),
and protected noise.

Layout (510 pt wide): the detected per-gate error budget at the SSB operating point (a)
uses independently calibrated operating-point terms in the left column (src/analysis/error_budget/ssb_budget.py); the triple-rail circuit (b)
sits directly above the LQCCD schematic (c), warped so its encode, U, XX, pre-recovery and
corrected stages fall on the LQCCD columns; the heating and force-amplitude limits (d) are below.
"""

from math import isclose
from pathlib import Path
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt

from config import EXPORTS_DIR
from config.style import add_panel_label, apply_style, logical_legend, PT_TO_INCHES
from figures.panels.lqccd_architecture_panel import STAGE_X, XLIM, YLIM, draw_architecture_panel
from figures.panels.triple_rail_panel import draw_triple_rail
from figures.panels.ssb_budget_panel import draw_ssb_budget_panel
from src.analysis.error_budget.ssb_budget import build_ssb_budget, total
from figures.panels.ultimate_limits_panel import draw_noise_panel
from figures.panels.channel_protection import WORK_REFERENCE_LABEL, _GateHandle, _gate_handler

WIDTH_PT = 510.0
LQCCD_LEFT_PT, LQCCD_WIDTH_PT, LQCCD_BOTTOM_PT = 256.0, 240.0, 150.0
LQCCD_HEIGHT_PT = LQCCD_WIDTH_PT * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
# The circuit extends left of the LQCCD to leave room for its ion labels.
CIRCUIT_LEFT_PT, CIRCUIT_SCALE = 216.0, 24.0  # pt per circuit unit
CIRCUIT_WIDTH_PT = LQCCD_LEFT_PT + LQCCD_WIDTH_PT - CIRCUIT_LEFT_PT
CIRCUIT_BOTTOM_PT = LQCCD_BOTTOM_PT + LQCCD_HEIGHT_PT + 6
CIRCUIT_HEIGHT_PT = 3.58 * CIRCUIT_SCALE
HEIGHT_PT = CIRCUIT_BOTTOM_PT + CIRCUIT_HEIGHT_PT + 12


def _axes(left, bottom, width, height, **kwargs):
    return plt.gcf().add_axes([left / WIDTH_PT, bottom / HEIGHT_PT,
                               width / WIDTH_PT, height / HEIGHT_PT], **kwargs)


def split_com_motion(row):
    """Assign the vacuum error to beyond Lamb–Dicke and the excess to finite temperature."""
    from src.analysis.error_channels.ssb_motion import exact_gram, gate_branches, metrics, thermal_channel

    branches = gate_branches()
    occupation = thermal_channel()["thermometry"]["nbar"]
    thermal = metrics(exact_gram(branches, occupation))
    vacuum = metrics(exact_gram(branches, 0.0))
    temperature = dict(key="motion_temperature", label="Finite temperature (COM)", group=row["group"])
    beyond_ld = dict(key="motion_oold", label="Beyond Lamb–Dicke", group=row["group"])
    for name in ("raw", "detected"):
        stage = row[name]
        if not isclose(thermal[name], stage["value"], rel_tol=1e-6, abs_tol=1e-14):
            raise ValueError(f"COM motion does not match the {name} budget allocation")
        baseline = vacuum[name]
        beyond_ld[name] = dict(stage, value=baseline, low=None, high=None)
        temperature[name] = dict(stage, **{
            field: stage[field] - baseline if stage[field] is not None else None
            for field in ("value", "low", "high")
        })
    return temperature, beyond_ld


def budget_for_plot(budget):
    """Format the labels and divide or combine allocations for panel a."""
    line_keys = {"line_field", "line_harmonics"}
    components = budget["components"]
    line_rows = [row for row in components if row["key"] in line_keys]
    combine_line_noise = len(line_rows) == len(line_keys)
    labels = {
        "d52_returns": r"Raman scattering to $D_{5/2}$",
        "scattering_loss": "Raman scattering to\n" r"$S_{1/2}$ and $D_{3/2}$",
        "ion_splitting": "Ion–ion Zeeman splitting",
        "transverse_field": "Transverse field noise (spin flips)",
        "motion_heating": "Motional heating",
        "d52_decay": r"Spontaneous $D_{5/2}$ decay",
    }

    rows = []
    for row in components:
        key = row["key"]
        if key == "line_field" and combine_line_noise:
            rows.append(dict(key="line_noise", label="Line noise", group=row["group"],
                             raw=total(line_rows, "raw"), detected=total(line_rows, "detected")))
        elif key == "line_harmonics" and combine_line_noise:
            continue
        elif key == "motion_thermal":
            rows.extend(split_com_motion(row))
        else:
            rows.append(dict(row, label=labels.get(key, row["label"])))
    return dict(budget, components=rows)


def build_figure(save=True, output_dir=None):
    """Compose vector panels at the manuscript's exact full width."""
    apply_style()
    fig = plt.figure(figsize=(WIDTH_PT * PT_TO_INCHES, HEIGHT_PT * PT_TO_INCHES))

    # Right edge stays clear of panel d's y label (x ~ 231 pt).
    budget = build_ssb_budget()
    budget_ax = _axes(102, 28, 120, HEIGHT_PT - 47)
    draw_ssb_budget_panel(budget_ax, budget_for_plot(budget), label_linespacing=1.3)
    fig.ssb_budget = budget

    architecture_ax = _axes(LQCCD_LEFT_PT, LQCCD_BOTTOM_PT, LQCCD_WIDTH_PT, LQCCD_HEIGHT_PT)
    draw_architecture_panel(architecture_ax)

    # Circuit stages on the LQCCD columns, in circuit units from the circuit's left edge.
    architecture_ax.apply_aspect()
    columns_pt = (architecture_ax.transData.transform([(x, 0) for x in STAGE_X])[:, 0]
                  / fig.dpi * 72)
    circuit_ax = _axes(CIRCUIT_LEFT_PT, CIRCUIT_BOTTOM_PT, CIRCUIT_WIDTH_PT, CIRCUIT_HEIGHT_PT)
    draw_triple_rail(circuit_ax, stage_x=(columns_pt - CIRCUIT_LEFT_PT) / CIRCUIT_SCALE,
                     xlim=(0, CIRCUIT_WIDTH_PT / CIRCUIT_SCALE), ion_labels=True)

    # Noise limits: heating and force amplitude on separate axes
    x_heat, x_force, w_sub = 262, 381, 113
    ax_rej_h = _axes(x_heat, 28, w_sub, 22)
    ax_rej_f = _axes(x_force, 28, w_sub, 22)
    ax_main_h = _axes(x_heat, 54, w_sub, 46, sharex=ax_rej_h)
    ax_main_f = _axes(x_force, 54, w_sub, 46, sharex=ax_rej_f, sharey=ax_main_h)
    # Phase-space insets at the right of each column, titled on their left.
    w_inset, h_inset, y_inset = 58, 30, 114
    ax_ins_h = _axes(x_heat + w_sub - w_inset, y_inset, w_inset, h_inset)
    ax_ins_f = _axes(x_force + w_sub - w_inset, y_inset, w_inset, h_inset)
    res = draw_noise_panel(
        ax_heating=ax_main_h,
        ax_force=ax_main_f,
        acceptance_ax_heating=ax_rej_h,
        acceptance_ax_force=ax_rej_f,
        inset_ax_heating=ax_ins_h,
        inset_ax_force=ax_ins_f,
        inset_heating_strength=.25,
        inset_force_delta=.25 * 2 / 3,
    )
    for x, title in ((x_heat, "Motional\nheating"), (x_force, "Force\namplitude")):
        fig.text((x + w_sub - w_inset - 2) / WIDTH_PT, (y_inset + h_inset / 2) / HEIGHT_PT, title,
                 ha="right", va="center", fontsize=7.0, linespacing=1.1)
    # One legend row for both columns, between the phase-space sketches and the plots.
    logical_legend(
        ax_main_h,
        handles=res["treatment_handles"] + [_GateHandle()],
        labels=[h.get_label() for h in res["treatment_handles"]] + [WORK_REFERENCE_LABEL],
        handler_map={_GateHandle: _gate_handler()},
        loc="lower center",
        bbox_to_anchor=((x_force + w_sub - x_heat) / 2 / w_sub, 1.0),
        ncol=4,
        frameon=False,
        fontsize=6.2,
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0.2,
    )
    fig.work_estimates = res["work_estimates"]

    top = HEIGHT_PT - 4
    letter_x = CIRCUIT_LEFT_PT + 22
    for lbl, px, py in (("a", 6, top), ("b", letter_x, top),
                        ("c", letter_x, LQCCD_BOTTOM_PT + LQCCD_HEIGHT_PT),
                        ("d", letter_x, y_inset + h_inset)):
        add_panel_label(fig, lbl, x=px / WIDTH_PT, y=py / HEIGHT_PT, va="top")

    if save:
        (REPO_ROOT / "results/ssb_error_budget_results.json").write_text(
            json.dumps(budget, indent=2) + "\n")
        directory = Path(output_dir or EXPORTS_DIR / "main")
        directory.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "svg", "png"):
            path = directory / f"fig_logical_limits.{suffix}"
            fig.savefig(path, dpi=250, bbox_inches=fig.bbox_inches)
            print(f"Exported: {path}")
    return fig


if __name__ == "__main__":
    build_figure()
