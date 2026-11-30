"""Illustrate ideal entangling-gate trajectories.

Trajectories evolve through 75% of the full gate time before arrowheads,
followed by dashed lines completing the circular loops back to the origin.
For opposite optical phases at the two ions, the force projection is
Delta M = m_1 - m_2. For constant matched forces the displacement is
alpha = (Delta M) (f/delta) (exp(-i delta t)-1).
One closed loop with f/delta=1/2 gives Phi=pi/2 and cross angle chi=pi.
The quadratures x=2 Re(alpha), p=2 Im(alpha) and guppy colors follow the
main panel, including its vector line rendering and opacity ramp.
No experimental data are used.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matplotlib.patches import Polygon
import numpy as np

from figures.panels.phase_space_colors import (
    M_VALUES,
    build_time_ordered_line_collection,
    get_guppy_colors,
)

FORCE_OVER_DETUNING = .5


def compute_ideal_trajectories(n_points=721, completion=1.):
    """Return circular arcs through completion*T without rescaling time."""
    if n_points < 3:
        raise ValueError("At least three points are required")
    if not 0 < completion <= 1:
        raise ValueError("Completion must lie in (0, 1]")
    time = np.linspace(0, completion, n_points)
    alpha_one = FORCE_OVER_DETUNING * np.expm1(-2j*np.pi*time)
    alpha_one[0] = 0
    if completion == 1:
        alpha_one[-1] = 0
    return {
        m: {"x": 2*m*alpha_one.real, "p": 2*m*alpha_one.imag, "t": time.copy()}
        for m in M_VALUES
    }


def direction_arrow(ax, m, time, color):
    """Center an arrowhead on the trajectory, tangent to its motion at t/T."""
    angle = 2*np.pi*time
    point = 2*m*FORCE_OVER_DETUNING*np.array([np.cos(angle)-1, -np.sin(angle)])
    tangent = m*np.array([-np.sin(angle), -np.cos(angle)])
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    # Anchor the triangle's centroid at the requested trajectory position.
    length = .68
    tip = point + (2/3)*length*tangent
    base = point - (1/3)*length*tangent
    ax.add_patch(Polygon([tip, base+.25*normal, base-.25*normal],
                         closed=True, facecolor=color, edgecolor="none", zorder=5))


def draw_ideal_phase_space(ax, *, arrow_time=.75):
    """Draw fading circular trajectories, faint fills, arrows, and dashed completions."""
    trajectories = compute_ideal_trajectories(n_points=577, completion=arrow_time)
    full_trajectories = compute_ideal_trajectories(n_points=721, completion=1.)
    dashed_trajectories = compute_ideal_trajectories(
        n_points=241, completion=1.
    )  # We will slice from t_start = min(1.0, arrow_time + gap) to 1.0

    colors = get_guppy_colors(M_VALUES)
    nonzero = [m for m in M_VALUES if m != 0]
    ax.set(aspect="equal", xlim=(-11.5, 11.5), ylim=(-6, 6), anchor="C")
    # Fill outer loops first using full closed circles.
    for m in sorted(nonzero, key=abs, reverse=True):
        points = np.column_stack([full_trajectories[m]["x"], full_trajectories[m]["p"]])
        ax.add_patch(Polygon(points, closed=True, facecolor=colors[m],
                             alpha=.025, edgecolor="none", zorder=-1))
    # Match the main-text phase-space panel exactly: rounded vector strokes,
    # chronological rendering, 0.85-point width, and linear time opacity.
    strokes = build_time_ordered_line_collection(
        trajectories, nonzero, colors, lw=.85, alpha_min=.08, alpha_max=1.,
    )
    ax.add_collection(strokes)
    for m in nonzero:
        direction_arrow(ax, m, arrow_time, colors[m])

    # Complete the circular trajectories with dashed lines (after a short gap for the arrow head)
    # The arrow extends (2/3)*0.68 ahead of arrow_time. The arc length for mode |m| is 2*pi*|m|*t.
    # We add an angular/time offset beyond the tip so every trajectory has a consistent gap.
    t_vals = dashed_trajectories[1]["t"]
    for m in nonzero:
        # Physical tip offset along circumference is (2/3) * length = (2/3) * 0.68.
        # Circumference is 2*pi*R = 2*pi*|m|.
        dt_tip = ((2/3) * 0.68) / (2 * np.pi * abs(m))
        dt_gap = 0.28 / (2 * np.pi * abs(m))  # fixed ~0.28 units of visual gap after the tip
        t_start = min(1.0, arrow_time + dt_tip + dt_gap)
        mask = t_vals >= t_start
        ax.plot(
            dashed_trajectories[m]["x"][mask],
            dashed_trajectories[m]["p"][mask],
            linestyle=(0, (2.2, 2.2)),
            color=colors[m],
            lw=.85,
            alpha=0.6,
            zorder=3,
        )

    # Delta M = 0 remains at the common start/end point.
    ax.plot(0, 0, "o", color=colors[0], ms=2.4, zorder=4)
    ax.axhline(0, color=".86", lw=.45, zorder=0)
    ax.axvline(0, color=".86", lw=.45, zorder=0)
    ax.set_axis_off()
    ax.text(10.8, -.55, r"$\langle\hat{x}\rangle$", fontsize=7,
            ha="center", va="top")
    ax.text(.45, 5.7, r"$\langle\hat{p}\rangle$", fontsize=7,
            ha="left", va="center")
    for m in (-5, 5):
        ax.text(-1.6*m, 5.6, rf"$\Delta M={m:+d}$", color=colors[m], fontsize=7,
                ha="center", va="bottom", gid="phase-space-M-label")
        ax.text(-1.8*m, 0, rf"$\Phi_{{{m:+d}}}$", color=colors[m],
                fontsize=6, ha="center", va="center", zorder=6)
    return strokes
