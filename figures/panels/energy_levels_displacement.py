"""Energy level diagram of 40Ca+ with D5/2 and P3/2 manifolds and force.

Illustrates the 6 D5/2 Zeeman states, 4 P3/2 intermediate states, off-resonant
Raman coupling components (four sigma+ and four sigma-) detuned by Delta,
the linear Zeeman shift of the D5/2 mJ states, and the corresponding linear
force vs mJ.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import matplotlib.colors as mcolors
import numpy as np

from src.analysis.calibrations.mj_displacement_rates import load_mj_displacement_rates


def add_energy_levels_displacement(fig, bounds=(0, 0, 1, 1), *, style_scale=1.0):
    """Draw both subpanels inside a figure rectangle, with optional style scaling."""
    left, bottom, width, height = bounds
    gs = fig.add_gridspec(
        2, 1, height_ratios=[2.2, 0.85], hspace=0.02,
        left=left + .19*width, right=left + .985*width,
        bottom=bottom + .14*height, top=bottom + .99*height,
    )
    ax_levels = fig.add_subplot(gs[0])
    ax_disp = fig.add_subplot(gs[1])
    draw_energy_levels_displacement(ax_levels, ax_disp)
    if style_scale != 1:
        for ax in (ax_levels, ax_disp):
            labels = (list(ax.texts) + [ax.xaxis.label, ax.yaxis.label]
                      + ax.get_xticklabels() + ax.get_yticklabels())
            for label in labels:
                label.set_fontsize(label.get_fontsize() * style_scale)
                arrow = getattr(label, "arrow_patch", None)
                if arrow is not None:
                    arrow.set_linewidth(arrow.get_linewidth() * style_scale)
                    arrow.set_mutation_scale(arrow.get_mutation_scale() * style_scale)
            for line in ax.lines + ax.get_xgridlines() + ax.get_ygridlines():
                line.set_linewidth(line.get_linewidth() * style_scale)
                line.set_markersize(line.get_markersize() * style_scale)
                line.set_markeredgewidth(line.get_markeredgewidth() * style_scale)
            for spine in ax.spines.values():
                spine.set_linewidth(spine.get_linewidth() * style_scale)
    return ax_levels, ax_disp


def draw_energy_levels_displacement(ax_levels, ax_disp):
    """Draw the energy-level diagram and state-dependent force subpanel."""
    # -------------------------------------------------------------------------
    # Upper Panel: 40Ca+ Energy Levels (D5/2 and P3/2) with Raman Transitions
    # -------------------------------------------------------------------------
    ax_levels.axis("off")
    # Share the horizontal window with the lower panel to retain column
    # alignment; extend only enough to fit the outermost level segments.
    ax_levels.set_xlim(-2.88, 2.88)
    ax_levels.set_ylim(-0.77, 2.22)

    d_m = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    delta_y_d = 0.12
    d_y = d_m * delta_y_d

    # Polarized Raman beam colors: opposite signs (+0.5 and -0.5) from guppy
    # guppy(0.75) = blue for sigma+, guppy(0.25) = crimson for sigma-
    c_sigplus = mcolors.to_hex(cmr.guppy(0.75))
    c_sigminus = mcolors.to_hex(cmr.guppy(0.25))
    ink = "#1e242b"
    gray_line = "#7a8591"

    # 1. Draw D5/2 Zeeman-split levels with stretched \left| and \right\rangle
    for m, y in zip(d_m, d_y):
        ax_levels.plot([m - 0.34, m + 0.34], [y, y], color=ink, lw=1.8, zorder=3)
        num = int(2 * abs(m))
        sign_str = "-" if m < 0 else "+"
        # Treat the sign as unary to avoid binary-operator spacing in a narrow panel.
        ket_str = rf"$\left|{{{sign_str}}}\frac{{{num}}}{{2}}\right\rangle$"
        ax_levels.text(
            m,
            y - 0.12,
            ket_str,
            ha="center",
            va="top",
            fontsize=6.4,
            color=ink,
        )

    ax_levels.text(
        -2.98,
        0.0,
        r"$D_{5/2}$",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=ink,
    )

    # 2. Draw P3/2 levels (unlabeled)
    p_m = np.array([-1.5, -0.5, 0.5, 1.5])
    y_p_base = 2.02
    delta_y_p = 0.06
    p_y = y_p_base + p_m * delta_y_p

    for m, y in zip(p_m, p_y):
        ax_levels.plot([m - 0.30, m + 0.30], [y, y], color=ink, lw=1.6, zorder=3)

    ax_levels.text(
        -2.98,
        y_p_base,
        r"$P_{3/2}$",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=ink,
    )

    # 3. Virtual levels detuned by Delta below P3/2
    detuning = 0.42
    y_virt = p_y - detuning
    for m, y_v in zip(p_m, y_virt):
        ax_levels.plot(
            [m - 0.30, m + 0.30], [y_v, y_v], "--", color="#98a2ac", lw=1.0, zorder=1
        )

    # Detuning indicator Delta
    ax_levels.annotate(
        "",
        xy=(1.95, p_y[-1]),
        xytext=(1.95, y_virt[-1]),
        arrowprops=dict(
            arrowstyle="<->", color=gray_line, lw=0.9, shrinkA=0, shrinkB=0
        ),
    )
    ax_levels.text(
        2.05,
        0.5 * (p_y[-1] + y_virt[-1]),
        r"$\Delta$",
        ha="left",
        va="center",
        fontsize=7.5,
        color=ink,
    )

    # 4. Off-resonant Raman beams with arrowheads on both ends (<|-|>)
    # Top ends are spaced on the virtual levels (dx_top = 0.08)
    # Bottom ends on the D5/2 levels are separated so sigma+ and sigma- arrows do not collide:
    # sigma+ terminates/originates at m_init + dx_bot, while sigma- is at m_init - dx_bot (dx_bot = 0.14)
    dx_top = 0.08
    dx_bot = 0.14

    # Four sigma+ transitions (q = +1, blue): m -> m + 1
    # Bottom on D5/2 at m_init + dx_bot; top on virtual level at m_fin - dx_top
    for m_init in [-2.5, -1.5, -0.5, 0.5]:
        m_fin = m_init + 1.0
        y_init = m_init * delta_y_d
        y_fin = y_virt[int(m_fin + 1.5)]
        if m_init == -2.5:
            sigma_plus_midpoint = (
                (m_init + dx_bot + m_fin - dx_top) / 2,
                (y_init + y_fin) / 2,
            )
        ax_levels.annotate(
            "",
            xy=(m_fin - dx_top, y_fin),
            xytext=(m_init + dx_bot, y_init),
            arrowprops=dict(
                arrowstyle="<|-|>",
                color=c_sigplus,
                lw=1.2,
                mutation_scale=6.5,
                shrinkA=2,
                shrinkB=2,
            ),
        )

    # Four sigma- transitions (q = -1, crimson): m -> m - 1
    # Bottom on D5/2 at m_init - dx_bot; top on virtual level at m_fin + dx_top
    for m_init in [-0.5, 0.5, 1.5, 2.5]:
        m_fin = m_init - 1.0
        y_init = m_init * delta_y_d
        y_fin = y_virt[int(m_fin + 1.5)]
        if m_init == 2.5:
            sigma_minus_midpoint = (
                (m_init - dx_bot + m_fin + dx_top) / 2,
                (y_init + y_fin) / 2,
            )
        ax_levels.annotate(
            "",
            xy=(m_fin + dx_top, y_fin),
            xytext=(m_init - dx_bot, y_init),
            arrowprops=dict(
                arrowstyle="<|-|>",
                color=c_sigminus,
                lw=1.2,
                mutation_scale=6.5,
                shrinkA=2,
                shrinkB=2,
            ),
        )

    # Center each label on its outermost arrow, with equal horizontal edge gaps.
    for sign, midpoint, color, offset, align, name in (
        ("+", sigma_plus_midpoint, c_sigplus, -3, "right", "plus"),
        ("-", sigma_minus_midpoint, c_sigminus, 3, "left", "minus"),
    ):
        ax_levels.annotate(
            rf"$\mathrm{{\sigma}}^{sign}$",
            xy=midpoint,
            xytext=(offset, 0),
            textcoords="offset points",
            color=color,
            fontsize=9.0,
            fontweight="bold",
            ha=align,
            va="center",
            gid=f"sigma-{name}-label",
        )

    # -------------------------------------------------------------------------
    # Lower Panel: measured displacement rate vs m_J
    # -------------------------------------------------------------------------
    ax_disp.set_xlim(-2.88, 2.88)
    ax_disp.set_xticks(d_m)
    ax_disp.set_xticklabels(
        [rf"${'-' if m < 0 else '+'}\frac{{{int(2 * abs(m))}}}{{2}}$" for m in d_m],
        fontsize=7.0,
    )
    ax_disp.set_xlabel(r"Zeeman state $m$", fontsize=8.0)
    ax_disp.set_ylabel("Displacement\n" + r"rate ($10^5$/s)", fontsize=7.5,
                       labelpad=1, linespacing=1.287)

    data = load_mj_displacement_rates()
    scale = 1e-5
    # Extrapolate beyond the visible range so the fit is clipped at both spines.
    fit_m = np.array([-3.0, 3.0])
    ax_disp.plot(fit_m, data.slope*scale*fit_m, "--", color="#909aa4", lw=0.9, zorder=1)
    for m, rate, err in zip(data.m_j, data.rate, data.err):
        col = cmr.guppy(0.5 + m / 5.0)
        ax_disp.errorbar(
            m, rate*scale, err*scale, fmt="o", color=col, mfc="white", mec=col,
            mew=1.4, ms=4.8, elinewidth=1.0, capsize=0, zorder=3,
        )

    ax_disp.grid(True, linestyle=":", alpha=0.4, linewidth=0.5)
    ax_disp.set_ylim(-2.2, 2.2)
    ax_disp.set_yticks([-1.5, 0.0, 1.5])
    ax_disp.axhline(0.0, color="#bcc4cc", lw=0.7, zorder=0)
