"""Exact-order motional trajectories for the waveform applied in RID 114204.

The 57.574 µs OxSmooth loops use the DMA samples reconstructed from the run archive (100 ns
holds, inverse-LUT amplitude, measured COM frequency). The SDF Rabi frequency is calibrated
with the noiseless exact-order logical gate; LD1 uses that same Rabi frequency. Plots use
optical interaction time, loop-local phase resets, and a frame rotating near the minimum applied
detuning (1.75 turns per loop). The zoomed panels span the loop-closure residual. Other noise and single-beam
tensor shifts are excluded to isolate motional LD effects.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

from figures.panels.phase_space_colors import (
    M_VALUES,
)


def build_lightness_line_collection(
    trajectories: Dict[int, Dict[str, np.ndarray]],
    m_colors: Dict[int, Tuple[float, ...]],
    lw: float,
    t_faint: float = 0.6,
) -> LineCollection:
    """Time-ordered opaque segments whose colour fades from near-white to full saturation.

    Opaque, lightness-only fading keeps overlapping short segments from showing seams at sharp corners.
    """
    m_values = list(trajectories)
    t = trajectories[m_values[0]]["t"]
    white = np.ones(3)
    segs, cols = [], []
    for k in range(len(t) - 1):
        weight = t_faint + (1.0 - t_faint) * (t[k] - t[0]) / (t[-1] - t[0])
        for m_val in m_values:
            x, p = trajectories[m_val]["x"], trajectories[m_val]["p"]
            segs.append([[x[k], p[k]], [x[k + 1], p[k + 1]]])
            cols.append((1.0 - weight) * white + weight * np.array(m_colors[m_val][:3]))
    return LineCollection(segs, colors=cols, linewidths=lw, capstyle="round")


def closure_fade_fraction(trajectories_rot: Dict[int, Dict[str, np.ndarray]], zoom_lim: float) -> float:
    """Fraction of the total time the slowest-converging trajectory spends inside the zoom box at the end."""
    fractions = []
    for tr in trajectories_rot.values():
        outside = np.flatnonzero(np.maximum(np.abs(tr["x"]), np.abs(tr["p"])) > zoom_lim)
        if len(outside):
            fractions.append(1.0 - tr["t"][outside[-1]] / tr["t"][-1])
    return max(fractions, default=0.03)


def draw_smooth_zoomed_trajectories(
    ax: plt.Axes,
    trajectories_rot: Dict[int, Dict[str, np.ndarray]],
    m_colors: Dict[int, Tuple[float, ...]],
    lw: float = 1.0,
    t_faint: float = 0.18,
    ramp_frac: float = 0.03,
    endpoint_ms: float = 4.8,
) -> None:
    """Render trajectories smoothly without segment overlap artifacts using lightness interpolation.

    The early part (1 - ramp_frac) is drawn as a continuous line per M state, lightness-tinted
    towards white at 100% opacity (t_faint=0.18). The final ramp_frac smoothly transitions the color
    to full saturation, drawing time steps chronologically so later times are drawn on top of earlier times,
    terminating cleanly at prominent circular markers.
    """
    white = np.array([1.0, 1.0, 1.0])

    # 1. Main continuous early bodies: drawn first (zorder=2)
    for m_val in M_VALUES:
        x = trajectories_rot[m_val]["x"]
        p = trajectories_rot[m_val]["p"]
        t = trajectories_rot[m_val]["t"]
        split_idx = int(np.searchsorted(t, (1.0 - ramp_frac) * t[-1]))
        base_rgb = np.array(m_colors[m_val][:3])
        faint_rgb = (1.0 - t_faint) * white + t_faint * base_rgb

        ax.plot(
            x[:split_idx],
            p[:split_idx],
            color=faint_rgb,
            lw=lw,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )

    # 2. Late-time segments drawn chronologically so later times are drawn on top of earlier times
    tails = {}
    for m_val in M_VALUES:
        x = trajectories_rot[m_val]["x"]
        p = trajectories_rot[m_val]["p"]
        t = trajectories_rot[m_val]["t"]
        split_idx = int(np.searchsorted(t, (1.0 - ramp_frac) * t[-1]))
        tails[m_val] = {
            "x": x[split_idx - 1 :],
            "p": p[split_idx - 1 :],
            "base_rgb": np.array(m_colors[m_val][:3]),
        }

    first_m = M_VALUES[0]
    n_tail = len(tails[first_m]["x"])

    for k in range(n_tail - 1):
        s = k / max(1, n_tail - 2)
        t_val = t_faint + s * (1.0 - t_faint)
        z = 3.0 + 0.01 * k
        for m_val in M_VALUES:
            x_tail = tails[m_val]["x"]
            p_tail = tails[m_val]["p"]
            base_rgb = tails[m_val]["base_rgb"]
            c_seg = (1.0 - t_val) * white + t_val * base_rgb
            ax.plot(
                [x_tail[k], x_tail[k + 1]],
                [p_tail[k], p_tail[k + 1]],
                color=c_seg,
                lw=lw,
                solid_capstyle="round",
                zorder=z,
            )

    # 3. Final circular points drawn above every tail segment
    z_end = 4.0 + 0.01 * n_tail
    for m_val in M_VALUES:
        x = trajectories_rot[m_val]["x"]
        p = trajectories_rot[m_val]["p"]
        base_rgb = np.array(m_colors[m_val][:3])
        ax.plot(
            x[-1],
            p[-1],
            marker="o",
            color=base_rgb,
            ms=endpoint_ms,
            markeredgecolor="black",
            markeredgewidth=0.55,
            alpha=1.0,
            zorder=z_end,
        )
