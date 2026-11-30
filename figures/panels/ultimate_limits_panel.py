"""Heating and force-amplitude protection-limit panel with phase-space insets."""

from typing import Dict

import cmasher as cmr
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator
import numpy as np

from config.style import logical_curve_style, style_data_axes
from src.analysis.code_protection.ultimate_limits import noise_curves, work_noise_estimates
from figures.panels.channel_protection import draw_work_reference, _label_curve, _scaling_text

INFIDELITY_YLIM = (1e-12, 0.3)
INFIDELITY_TICKS = (1e-12, 1e-9, 1e-6, 1e-3)
REJECTED_TICKS = (1e-3, 1e-2)
# Factor beyond the curves' p range, so the end tick labels stay within each axis.
X_PAD = 10 ** 0.2


def _fit_limits(ax: plt.Axes, curves, pad: float = .35) -> None:
    points = np.concatenate(curves)
    ax.set_aspect("equal")
    ax.set_xlim(-np.abs(points.real).max() - pad, np.abs(points.real).max() + pad)
    ax.set_ylim(-np.abs(points.imag).max() - pad, np.abs(points.imag).max() + pad)
    ax.axis("off")


def draw_phase_space_heating(ax: plt.Axes, strength: float = 0.04669026207841141) -> None:
    """Draw 11-branch phase space trajectory with motional heating of the given strength.

    The default strength gives a 10% uncorrected error.
    """
    u = np.linspace(0, 1, 401)
    alpha_unit = 0.5 * (1.0 - np.exp(2j * np.pi * u))
    m_values = list(range(-5, 6))
    colors_m = cmr.guppy(np.linspace(0, 1, 11))

    rng = np.random.default_rng(20261022)
    noise = np.cumsum(
        (rng.normal(size=len(u)) + 1j * rng.normal(size=len(u)))
        * np.sqrt(strength * np.diff(u, prepend=0) / 2)
    )

    curves = []
    for idx, m in enumerate(m_values):
        ideal = m * alpha_unit
        z = ideal + noise
        curves += [ideal, z]
        col = colors_m[idx]
        if m != 0:
            ax.plot(ideal.real, ideal.imag, color=col, ls=":", lw=0.4, alpha=0.45, zorder=1)
        polygons = np.stack([ideal[:-1], ideal[1:], z[1:], z[:-1]], axis=1)
        vertices = np.stack([polygons.real, polygons.imag], axis=-1)
        ax.add_collection(
            PolyCollection(vertices, facecolors=[col], edgecolors="none", alpha=0.22, zorder=1.5)
        )
        ax.plot(z.real, z.imag, color=col, lw=0.65, zorder=2)
        ax.plot(z[-1].real, z[-1].imag, "o", color=col, ms=1.3, zorder=3)

    _fit_limits(ax, curves)


def draw_phase_space_force(ax: plt.Axes, delta: float = 0.08875372096953314) -> None:
    """Draw 11-branch phase space trajectory with fractional force change delta.

    The default delta gives a 10% uncorrected error.
    """
    u = np.linspace(0, 1, 401)
    alpha_unit = 0.5 * (1.0 - np.exp(2j * np.pi * u))
    m_values = list(range(-5, 6))
    colors_m = cmr.guppy(np.linspace(0, 1, 11))

    curves = []
    for idx, m in enumerate(m_values):
        ideal = m * alpha_unit
        z = (1 + delta) * ideal
        curves += [ideal, z]
        col = colors_m[idx]
        if m != 0:
            ax.plot(ideal.real, ideal.imag, color=col, ls=":", lw=0.4, alpha=0.45, zorder=1)
        polygons = np.stack([ideal[:-1], ideal[1:], z[1:], z[:-1]], axis=1)
        vertices = np.stack([polygons.real, polygons.imag], axis=-1)
        ax.add_collection(
            PolyCollection(vertices, facecolors=[col], edgecolors="none", alpha=0.22, zorder=1.5)
        )
        ax.plot(z.real, z.imag, color=col, lw=0.65, zorder=2)
        ax.plot(z[-1].real, z[-1].imag, "o", color=col, ms=1.3, zorder=3)

    _fit_limits(ax, curves)


def draw_noise_panel(
    ax_heating: plt.Axes,
    ax_force: plt.Axes,
    acceptance_ax_heating: plt.Axes,
    acceptance_ax_force: plt.Axes,
    inset_ax_heating: plt.Axes,
    inset_ax_force: plt.Axes,
    inset_heating_strength: float = 0.04669026207841141,
    inset_force_delta: float = 0.08875372096953314,
) -> Dict[str, object]:
    """Draw equal-raw-error protection curves and phase-space insets.

    Draws two side-by-side subpanels:
      - Left: Motional Heating (collective Gaussian phase noise theta S)
      - Right: Force Amplitude (fractional force fluctuation delta)
    with lower rejection strips and upper phase-space insets.
    """
    data = noise_curves(minimum=5e-5, maximum=0.18)  # past both x limits
    x = data["x"]
    categories = ("raw", "error_corrected", "error_detected")
    styles = {key: logical_curve_style(key) for key in categories}
    colors = {key: style["color"] for key, style in styles.items()}
    labels = {"raw": "Raw", "error_corrected": "Error corrected", "error_detected": "Error detected"}
    treatment_handles = [
        Line2D([], [], **styles[key], lw=1.0, label=labels[key]) for key in categories
    ]

    # Two separate side-by-side subpanels
    # 1. Left subpanel: Heating
    curves_h = data["families"]["heating"]
    for cat in categories:
        ax_heating.plot(x, curves_h[cat], **styles[cat], lw=1.0)
    acceptance_ax_heating.plot(
        x, curves_h["rejection_probability"], **styles["error_detected"], lw=1.0
    )

    # 2. Right subpanel: Force amplitude
    curves_f = data["families"]["force_amplitude"]
    for cat in categories:
        ax_force.plot(x, curves_f[cat], **styles[cat], lw=1.0)
    acceptance_ax_force.plot(
        x, curves_f["rejection_probability"], **styles["error_detected"], lw=1.0
    )

    # Axes scaling & styling
    for ax in (ax_heating, ax_force, acceptance_ax_heating, acceptance_ax_force):
        style_data_axes(ax)
    xlim = (1e-4 / X_PAD, 0.1 * X_PAD)  # includes the calibrated force-noise marker
    for ax in (ax_heating, ax_force):
        ax.set(xscale="log", yscale="log", xlim=xlim, ylim=INFIDELITY_YLIM)
        ax.tick_params(labelbottom=False, labelsize=6.5)
        ax.xaxis.set_minor_formatter(NullFormatter())

    ax_heating.set_yticks(INFIDELITY_TICKS)
    ax_heating.yaxis.set_minor_locator(LogLocator(base=10, subs=[]))
    ax_heating.yaxis.set_minor_formatter(NullFormatter())
    ax_heating.set_ylabel("Infidelity", fontsize=7)

    ax_force.tick_params(labelleft=False)
    ax_force.yaxis.set_minor_locator(NullLocator())
    ax_force.yaxis.set_minor_formatter(NullFormatter())

    xlabel = r"Raw Bell infidelity $p$"
    acceptance_ax_heating.set(
        xscale="log",
        yscale="log",
        xlim=xlim,
        ylim=(7e-4, 0.2),
        ylabel="Rejected",
        xlabel=xlabel,
    )
    acceptance_ax_heating.set_yticks(REJECTED_TICKS)
    acceptance_ax_heating.yaxis.set_minor_locator(NullLocator())
    acceptance_ax_heating.yaxis.set_minor_formatter(NullFormatter())
    acceptance_ax_heating.xaxis.set_minor_formatter(NullFormatter())
    acceptance_ax_heating.tick_params(labelsize=6.5)
    acceptance_ax_heating.yaxis.label.set_size(7)
    acceptance_ax_heating.xaxis.label.set_size(7)

    acceptance_ax_force.set(
        xscale="log",
        yscale="log",
        xlim=xlim,
        ylim=(7e-4, 0.2),
        xlabel=xlabel,
    )
    acceptance_ax_force.set_yticks(REJECTED_TICKS)
    acceptance_ax_force.yaxis.set_minor_locator(NullLocator())
    acceptance_ax_force.yaxis.set_minor_formatter(NullFormatter())
    acceptance_ax_force.xaxis.set_minor_formatter(NullFormatter())
    acceptance_ax_force.tick_params(labelleft=False, labelsize=6.5)
    acceptance_ax_force.xaxis.label.set_size(7)

    # Match the reference bands and scaling labels in Extended Data Fig. 1d.
    work = work_noise_estimates()
    for family, ax, rejection_ax in (
        ("heating", ax_heating, acceptance_ax_heating),
        ("force_amplitude", ax_force, acceptance_ax_force),
    ):
        record = work[family]
        draw_work_reference(ax, record["estimate"])
        draw_work_reference(rejection_ax, record["estimate"])
        p = record["estimate"][0]
        for treatment in categories:
            value = record["metrics"][treatment]
            below = value < INFIDELITY_YLIM[0]
            ax.plot(p, INFIDELITY_YLIM[0] * 10**.45 if below else value,
                    "v" if below else "o", ms=3.0 if below else 2.6,
                    mfc="white", mec=colors[treatment], mew=.8, zorder=5)
        c = dict(raw=x, corrected=data["families"][family]["error_corrected"],
                 detected=data["families"][family]["error_detected"])
        for treatment, key in (("error_corrected", "corrected"), ("error_detected", "detected")):
            _label_curve(ax, c, key, _scaling_text(x, c[key]), colors[treatment], p, family)

    # Insets
    draw_phase_space_heating(inset_ax_heating, inset_heating_strength)
    draw_phase_space_force(inset_ax_force, inset_force_delta)

    return dict(
        data=data,
        treatment_handles=treatment_handles,
        colors=colors,
        work_estimates=work,
    )
