"""Methods figure: the spin-cat codewords and their protection against entangling-gate errors.

Panels:
  (a) Codewords |0_L> = |-5/2>_X and |1_L> = |+5/2>_X on the J_z basis: binomial
      amplitudes sqrt(C(5, k)/32), with alternating signs for |1_L>.
  (b) The J_x eigenstates ordered by m_x and grouped into the logical shell and the error
      shells E1, E2: J_z only couples neighbouring m_x, so five J_z steps separate the
      codewords. Errors up to J_z^2 are corrected, up to J_z^4 detected.
  (c) Knill-Laflamme matrix |<0|E_a† E_b|1>| for E in {I, J_z, ..., J_z^4} (square area ∝
      value, normalized by J^(a+b)): zero for all pairs of correctable errors {I, J_z, J_z^2}
      and for every error paired with I (detectable up to J_z^4). The diagonal condition
      <0|E_a†E_b|0> = <1|E_a†E_b|1> holds for all pairs.
  (d) Error channels of the logical entangling gate and of memory, acting on the logical
      Bell state of two ions (``src.analysis.code_protection.codeword_resilience``): Bell infidelity raw,
      after ideal local recovery, and undetected after error detection, versus the raw
      Bell infidelity p, with the small-p scaling of the residual errors. Dashed line and
      points: this gate, at the raw error of the matching error-budget rows.

Generates:
  - exports/methods/fig_codeword_resilience.pdf
  - exports/methods/fig_codeword_resilience.png
"""

from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

from config import EXPORTS_DIR
from config.style import COLORS, FULL_WIDTH, add_panel_label, apply_style, logical_curve_style, style_data_axes
from src.analysis.code_protection.codeword_resilience import (
    J,
    channel_curves,
    channels,
    codeword_amplitudes,
    gate_estimates,
    operators,
    scaling_exponent,
)
from src.analysis.code_protection.codeword_resilience import codewords
from src.analysis.error_channels.driven_mode_temperature import small_temperature_scaling
from figures.panels.channel_protection import (
    WORK_REFERENCE_LABEL, _GateHandle, _gate_handler, _label_curve, _scaling_text, draw_work_reference,
)

SHELL_COLORS = {0: mcolors.to_hex(cmr.guppy(1.0)), 1: mcolors.to_hex(cmr.guppy(0.8)),
                2: mcolors.to_hex(cmr.guppy(0.6))}
PROTECTION_COLORS = {"correctable": COLORS["vermillion"], "detectable": COLORS["green"]}
INK = "#283541"
MUTED = "#67727C"
P_RANGE = (2e-7, 1e-1)  # left edge clear of the 1e-6 tick
Y_RANGE = (1e-12, 1)
Y_FLOOR = 1e-20
STYLE = {m: logical_curve_style(m) for m in ("raw", "corrected", "detected")}
LABEL = {"raw": "Raw", "corrected": "Error corrected", "detected": "Error detected"}


def plot_codewords(axes) -> None:
    """Panel (a): codeword amplitudes on |m>_z, |0> above |1>."""
    amps = codeword_amplitudes()
    m = np.arange(J, -J - 1, -1)
    for ax, key, lab in zip(axes, ("0", "1"), (r"$|\mathbb{0}\rangle$", r"$|\mathbb{1}\rangle$")):
        ax.bar(m, amps[key], width=0.6, color=SHELL_COLORS[0], lw=0, zorder=2)
        ax.axhline(0, color=INK, lw=0.5, zorder=3)
        style_data_axes(ax)
        ax.set_xticks(m)
        ax.set_ylim(-0.72, 0.72)
        ax.set_yticks([-0.5, 0, 0.5])
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", labelsize=5.5)
        ax.text(0.03, 0.93, lab, transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                color=INK)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xticklabels([f"{int(2 * v):+d}/2".replace("-", "−") for v in m], fontsize=5.5)
    axes[1].set_xlabel(r"$m_z$", labelpad=1)
    fig = axes[0].figure
    top, bot = axes[0].get_position(), axes[1].get_position()
    fig.text(top.x0 - 0.05, 0.5 * (top.y1 + bot.y0), "Amplitude", rotation=90, ha="center",
             va="center", fontsize=7.0)


def plot_shells(ax: plt.Axes) -> None:
    """Panel (b): J_x eigenstates as shells, coupled pairwise by J_z."""
    order = [(-2.5, 0, r"$|\mathbb{0}\rangle$"), (-1.5, 1, r"$|\mathcal{E}_1\mathbb{0}\rangle$"),
             (-0.5, 2, r"$|\mathcal{E}_2\mathbb{0}\rangle$"), (0.5, 2, r"$|\mathcal{E}_2\mathbb{1}\rangle$"),
             (1.5, 1, r"$|\mathcal{E}_1\mathbb{1}\rangle$"), (2.5, 0, r"$|\mathbb{1}\rangle$")]
    for x, shell, lab in order:
        col = SHELL_COLORS[shell]
        ax.plot([x - 0.3, x + 0.3], [0, 0], color=col, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.text(x, -0.16, lab, ha="center", va="top", fontsize=6.0, color=col)
        ax.text(x, 0.1, f"{int(2 * x):+d}/2".replace("-", "−"), ha="center", va="bottom",
                fontsize=5.0, color=MUTED)
    for x in np.arange(-2.5, 2.5):
        ax.add_patch(FancyArrowPatch((x + 0.12, 0.42), (x + 0.88, 0.42), arrowstyle="<|-|>",
                                     mutation_scale=5, lw=0.6, color=INK,
                                     connectionstyle="arc3,rad=-0.75", zorder=2))
        ax.text(x + 0.5, 0.71, r"$\hat J_z$", ha="center", va="bottom", fontsize=5.5, color=INK)
    # Mirrored arrows show protection starting from either codeword.
    for label, y, limit in (("correctable", -0.57, 2), ("detectable", -1.09, 4)):
        ax.text(0, y, rf"{label}: $\hat J_z^{{\,k}},\ k\leq {limit}$",
                ha="center", va="center", fontsize=5.3, color=PROTECTION_COLORS[label])
    for x0, x1, y, kind in ((-2.5, -0.5, -0.75, "correctable"),
                              (2.5, 0.5, -0.75, "correctable"),
                              (-2.5, 1.5, -1.25, "detectable"),
                              (2.5, -1.5, -1.39, "detectable")):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                     mutation_scale=5, lw=0.85,
                                     color=PROTECTION_COLORS[kind], shrinkA=0, shrinkB=0))
    ax.text(0, 1.3, r"$\hat J_x$ eigenstates $|m\rangle_X$", ha="center", va="bottom", fontsize=6.0,
            color=INK)
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-1.65, 1.6)
    ax.axis("off")


def plot_kl(ax: plt.Axes, cax: plt.Axes) -> None:
    """Panel (c): Knill-Laflamme matrix |<0|E_a† E_b|1>| / J^(a+b) for E = I ... J_z^5."""
    _, _, jz = operators()
    code = codewords()
    n = 6
    vals = np.array([[abs(code[:, 0].conj() @ np.linalg.matrix_power(jz, a + b) @ code[:, 1]) / J ** (a + b)
                      for b in range(n)] for a in range(n)])
    im = ax.imshow(vals, cmap=cmr.voltage_r, vmin=0, vmax=0.06, origin="upper", aspect="equal")
    corr_c, det_c = PROTECTION_COLORS["correctable"], PROTECTION_COLORS["detectable"]
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 3, 3, fill=False, ec=corr_c, lw=1.1, zorder=3))
    ax.add_patch(plt.Rectangle((-0.42, -0.42), 4.84, 0.84, fill=False, ec=det_c, lw=1.0,
                               ls=(0, (2.5, 1.5)), zorder=3))
    ax.text(1.0, 2.05, "corrected", ha="center", va="center", fontsize=5.0, color=corr_c)
    ax.text(3.45, 0.0, "detected", ha="center", va="center", fontsize=4.8, color=det_c)
    labels = ["$\hat{I}$"] + [rf"$\hat J_z^{{{k}}}$" if k > 1 else r"$\hat J_z$" for k in range(1, n)]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=5.3)
    ax.set_yticklabels(labels, fontsize=5.3)
    ax.tick_params(length=0, pad=1.5, top=False, right=False)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color("#8C96A1")
    ax.set_xlabel(r"$\hat E_b$", labelpad=1)
    ax.set_ylabel(r"$\hat E_a$", labelpad=4)
    cb = ax.figure.colorbar(im, cax=cax, ticks=[0, 0.03, 0.06], orientation="horizontal")
    cb.outline.set_linewidth(0.5)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(length=1.5, width=0.5, labelsize=5.3, pad=1)
    cb.ax.set_title(r"$|\langle\mathbb{0}|\hat E_a^\dagger \hat E_b|\mathbb{1}\rangle|\,/\,J^{a+b}$",
                    fontsize=6.0, pad=8)


def plot_channels(fig: plt.Figure, gs, curves) -> list:
    """Panel (d): one small log-log panel per channel, legend in the last slot."""
    axes = []
    chans = channels()
    estimates = gate_estimates()
    floor_y = Y_RANGE[0] * 10 ** 0.45  # marker height for detected errors below the axis
    for k, (key, ch) in enumerate(chans.items()):
        i = k + 1  # slot 0 (top left) holds the legend
        ax = fig.add_subplot(gs[i // 4, i % 4])
        axes.append(ax)
        c = curves[key]
        raw = c["raw"]
        # raw drawn wider underneath so it stays visible where the curves coincide
        for m, lw, z in (("raw", 1.5, 1), ("corrected", 0.9, 2), ("detected", 0.9, 3)):
            y = np.where(c[m] > Y_FLOOR, c[m], np.nan)
            ax.plot(raw, y, lw=lw, **STYLE[m], zorder=z)
        ax.set(xscale="log", yscale="log", xlim=P_RANGE, ylim=Y_RANGE)
        # The markers read the plotted model at the SSB raw-error reference.
        estimate = estimates[key]
        p_est = estimate[0]
        draw_work_reference(ax, estimate)
        ax.plot(p_est, p_est, "o", ms=2.6, mfc="white", mec=STYLE["raw"]["color"], mew=0.8, zorder=5)
        det = c["detected"]
        good = det > Y_FLOOR
        y_det = (float(np.exp(np.interp(np.log(p_est), np.log(raw[good]), np.log(det[good]))))
                 if good.any() else 0.0)
        if y_det >= Y_RANGE[0]:
            ax.plot(p_est, y_det, "o", ms=2.6, mfc="white", mec=STYLE["detected"]["color"], mew=0.8,
                    zorder=5)
        else:  # off the bottom of the plot (or exactly zero)
            ax.plot(p_est, floor_y, "v", ms=3.4, mfc="white", mec=STYLE["detected"]["color"], mew=0.8,
                    zorder=5, clip_on=False)
        ax.set_xticks([1e-6, 1e-4, 1e-2])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
        ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
        ax.yaxis.set_minor_formatter(NullFormatter())
        style_data_axes(ax)
        ax.tick_params(labelsize=5.5)
        ax.set_title(ch.title, fontsize=6.0, pad=2)
        for m in ("corrected", "detected"):
            color = STYLE[m]["color"]
            if not np.any(c[m] > Y_FLOOR):  # beside its below-axis marker
                ax.annotate("$= 0$", xy=(p_est, floor_y), xytext=(-5, 3), textcoords="offset points",
                            ha="right", va="center", fontsize=5.5, color=color)
                continue
            if key in ("spec", "temperature") and m == "detected":
                # High occupation and weak phase errors: the tenth thermal moment
                # scales as the variance to the fifth power.
                text = r"$\propto p^5$"
            elif key == "spec":
                text = r"$\propto p^2$"
            elif key == "temperature":
                coefficient = small_temperature_scaling()["corrected_per_p"]
                mantissa, exponent = f"{coefficient:.0e}".split("e")
                text = rf"$\approx {mantissa}\times10^{{{int(exponent)}}}\,p$"
            elif key == "unequal" and m == "detected":
                # The undetected error grows as the sixth power of the raw error
                # (fitted slope 5.9; the curve is at the numerical floor for small p).
                text = r"$\propto p^6$"
            else:
                text = _scaling_text(raw, c[m])
            _label_curve(ax, c, m, text, color, p_est, key)
        if i % 4 and i != 1:  # first panel of each row keeps its y tick labels
            ax.tick_params(labelleft=False)
        if i // 4 == 1:
            ax.set_xlabel(r"Raw Bell infidelity $p$", fontsize=6.5)
        else:
            ax.tick_params(labelbottom=False)
    top_pos, bot_pos = gs[0, 0].get_position(fig), gs[1, 0].get_position(fig)
    fig.text(top_pos.x0 - 0.045, 0.5 * (top_pos.y1 + bot_pos.y0), "Bell infidelity", rotation=90,
             ha="center", va="center", fontsize=6.5)
    leg_ax = fig.add_subplot(gs[0, 0])
    leg_ax.axis("off")
    handles = [Line2D([], [], lw=0.9, **STYLE[m]) for m in ("detected", "corrected", "raw")]
    labels = [LABEL[m] for m in ("detected", "corrected", "raw")]
    gate = _GateHandle()
    off = Line2D([], [], marker="v", ms=3.4, mfc="white", mec=STYLE["detected"]["color"], mew=0.8,
                 ls="none")
    leg_ax.legend(handles + [gate, off], labels + [WORK_REFERENCE_LABEL, "Detected, below axis"],
                  handler_map={_GateHandle: _gate_handler()}, loc="center left",
                  bbox_to_anchor=(-0.02, 0.5),
                  frameon=False, handlelength=1.8, fontsize=6.0, labelspacing=0.7)
    return [leg_ax] + axes


def build_figure(save: bool = True, output_dir: Optional[Path] = None) -> plt.Figure:
    """Build and export the codeword Methods figure."""
    apply_style()
    curves = channel_curves(P_RANGE)
    fig = plt.figure(figsize=(FULL_WIDTH, 4.6))
    top = (0.94, 0.70)
    h_a = (top[0] - top[1] - 0.03) / 2
    ax_a = [fig.add_axes([0.08, top[0] - h_a, 0.27, h_a]), fig.add_axes([0.08, top[1], 0.27, h_a])]
    ax_b = fig.add_axes([0.39, top[1] - 0.05, 0.34, top[0] - top[1] + 0.07])
    c_h = top[0] - top[1] - 0.035  # room above for a horizontal colour bar
    c_w = c_h * 4.6 / FULL_WIDTH
    c_x = 0.985 - c_w
    ax_c = fig.add_axes([c_x, top[1] - 0.005, c_w, c_h])
    cax_c = fig.add_axes([c_x + 0.1 * c_w, top[1] + c_h + 0.006, 0.8 * c_w, 0.009])
    gs = fig.add_gridspec(2, 4, left=0.07, right=0.98, top=0.555, bottom=0.085, hspace=0.42,
                          wspace=0.12)
    plot_codewords(ax_a)
    plot_shells(ax_b)
    plot_kl(ax_c, cax_c)
    axes_d = plot_channels(fig, gs, curves)

    add_panel_label(ax_a[0], "a", x=-0.36, y=1.12)
    add_panel_label(ax_b, "b", x=-0.02, y=1.0)
    pos_a = ax_a[0].get_position()
    label_y = pos_a.y0 + 1.12 * pos_a.height  # align the letter with a and b
    add_panel_label(fig, "c", x=c_x - 0.075, y=label_y)
    add_panel_label(axes_d[1], "d", x=-1.42, y=1.12)

    for key, c in curves.items():
        if key == "temperature":
            print("temperature: thermal Fock sum; no single power law across the displayed range")
            continue
        print(f"{key}: corrected ~ p^{scaling_exponent(c['raw'], c['corrected']):.2f}, "
              f"detected ~ p^{scaling_exponent(c['raw'], c['detected']):.2f}")

    if save:
        folder = Path(output_dir or (EXPORTS_DIR / "methods"))
        folder.mkdir(parents=True, exist_ok=True)
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            path = folder / f"fig_codeword_resilience.{ext}"
            fig.savefig(path, **kw)
            print(f"Exported: {path}")
    return fig


if __name__ == "__main__":
    build_figure()
