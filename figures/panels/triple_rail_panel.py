"""Two compact triple-rail logical qubits with an error-transparent XX gate.

Syndrome histories are schematic: ion 1 has a memory error and a second error
inside the gate, while ion 2 has its only error inside the gate. Illustrative
logical states are computed from U1=Ry(pi/4), U2=Ry(pi/3), and R^L_XX(pi/2).
Entangled snapshots show only antipodal local Schmidt directions.
The paired curves denote joint correlations, which
cannot be reconstructed from the local reduced states alone.
"""

import cmasher as cmr
from matplotlib.axes import Axes
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path
import numpy as np

from figures.panels.bloch_sphere import COLORS, draw_bloch_icon
from figures.panels.circuit_arrows import braided_entanglement, gradient_arrow


GATE = "#72519A"
ERROR_COLORS = (cmr.guppy(0.0), cmr.guppy(0.2))
RECOVERY = cmr.guppy(1.0)
RAIL_WIDTH = .75
ICON_RADII = (.245, .214, .184)
RAIL_YS = ((3.22, 2.70, 2.18), (1.40, .88, .36))
SNAPSHOT_XS = (.29, 1.32, 2.65, 4.60, 6.48)
OCCUPIED_SECTORS = ((0, 1, 1, 2, 0), (0, 0, 0, 1, 0))
# Encode snapshot, U gates, XX gate, pre-recovery snapshot, corrected output.
STAGE_ANCHORS = (.29, 1.99, 3.655, 4.60, 6.48)
U_HALF_WIDTH, XX_HALF_WIDTH = .33, .565
# Upright lightning bolt, tip at the origin, height 1.
_BOLT = np.array([(0, 0), (.224, .619), (.005, .548), (.102, 1), (-.114, .905),
                  (-.219, .405), (-.010, .452)])


def error_label_style(color) -> dict:
    """Readable error-operator text: slightly emboldened, on a white halo."""
    return dict(color=color, path_effects=[
        pe.Stroke(linewidth=2.2, foreground="white"), pe.Stroke(linewidth=.35, foreground=color), pe.Normal()])


def lightning_bolt(ax: Axes, top, tip, color, width=1.0, zorder=10) -> None:
    """Lightning bolt from ``top`` down to its point at ``tip`` (data units, equal aspect)."""
    height = top[1] - tip[1]
    points = _BOLT * [width * height, height] + tip
    ax.add_patch(Polygon(points, closed=True, facecolor=color, edgecolor="white",
                         linewidth=.3, joinstyle="miter", zorder=zorder))


def illustrative_states():
    """Return initial, prepared, and reduced output vectors for both ions.

    The pure joint output has concurrence 1/sqrt(8). Each local output has
    Bloch length sqrt(7/8), with Schmidt weights (1 +/- sqrt(7/8))/2.
    """
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    paulis = (x, y, z)
    initial = (np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex))
    u1 = np.cos(np.pi/8)*identity - 1j*np.sin(np.pi/8)*y
    u2 = np.cos(np.pi/6)*identity - 1j*np.sin(np.pi/6)*y
    prepared = (u1 @ initial[0], u2 @ initial[1])
    xx = (np.eye(4) - 1j*np.kron(x, x))/np.sqrt(2)
    joint = (xx @ np.kron(*prepared)).reshape(2, 2)
    reduced = (joint @ joint.conj().T, joint.T @ joint.conj())

    def bloch(rho):
        return np.array([np.trace(rho @ p).real for p in paulis])

    return (
        tuple(bloch(np.outer(v, v.conj())) for v in initial),
        tuple(bloch(np.outer(v, v.conj())) for v in prepared),
        tuple(bloch(rho) for rho in reduced),
    )


def curly_brace(ax: Axes, x: float, y0: float, y1: float, width: float, color, lw=.7) -> None:
    """Vertical brace from y0 to y1 whose tip points left, ``width`` from x."""
    mid, q, half = (y0 + y1) / 2, min(width, (y1 - y0) / 4), x - width / 2
    vertices = [(x, y1), (half, y1), (half, y1 - q), (half, mid + q), (half, mid), (x - width, mid),
                (half, mid), (half, mid - q), (half, y0 + q), (half, y0), (x, y0)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(vertices, codes), fill=False, edgecolor=color, lw=lw,
                           capstyle="round", zorder=5))


def draw_triple_rail(ax: Axes, stage_x=None, xlim=None, ion_labels=False) -> None:
    """Draw two logical qubits, a shared XX operation, and local recovery.

    ``stage_x`` places the STAGE_ANCHORS at given x (same units as y), warping
    horizontal positions piecewise linearly with the gate boxes kept at natural
    width; ``xlim`` then sets the x range.
    """
    if stage_x is None:
        def X(x):
            return np.asarray(x, dtype=float)
    else:
        a, s = STAGE_ANCHORS, stage_x
        src = [a[0] - 1, a[0], a[1] - U_HALF_WIDTH, a[1], a[1] + U_HALF_WIDTH,
               a[2] - XX_HALF_WIDTH, a[2], a[2] + XX_HALF_WIDTH, a[3], a[4], a[4] + 1]
        dst = [s[0] - 1, s[0], s[1] - U_HALF_WIDTH, s[1], s[1] + U_HALF_WIDTH,
               s[2] - XX_HALF_WIDTH, s[2], s[2] + XX_HALF_WIDTH, s[3], s[4], s[4] + 1]
        if np.any(np.diff(dst) <= 0):
            raise ValueError("Stage positions leave no room for the gate boxes")

        def X(x):
            return np.interp(x, src, dst, left=np.nan, right=np.nan)
    ax.set(xlim=xlim or (0, 7), ylim=(0, 3.58), aspect="equal")
    ax.set_axis_off()
    initial, prepared, reduced = illustrative_states()

    def text(x, y, label, *, color=GATE, size=6.8, **kwargs):
        return ax.text(X(x), y, label, color=color, fontsize=size,
                       ha="center", va="center", zorder=20, **kwargs)

    def box(x, y, width, height, **kwargs):
        return FancyBboxPatch((X(x), y), X(x + width) - X(x), height, **kwargs)

    def wire_color(sector):
        return .70*np.asarray(COLORS[sector][:3]) + .30

    # Separate one-ion operations and one shared operation on the two logical
    # qubits. The shared box includes all nine syndrome-pair blocks implicitly.
    gate_bounds = [(1.66, ys[-1] - .23, .66, 1.50) for ys in RAIL_YS]
    gate_bounds.append((3.09, .14, 1.13, 3.30))
    for x, y, width, height in gate_bounds:
        ax.add_patch(box(
            x, y, width, height,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="#F3EFF8", edgecolor="none", zorder=0,
        ))
    ax.add_patch(box(
        3.255, 1.55, .80, .48,
        boxstyle="round,pad=0,rounding_size=0.05",
        facecolor="white", edgecolor="none", zorder=9,
    ))
    text(3.655, 1.79, r"$\widehat{XX}_L$", size=7.5)

    for ion, ys in enumerate(RAIL_YS):
        for sector, (y, radius) in enumerate(zip(ys, ICON_RADII)):
            previous = None
            for stage, x in enumerate(SNAPSHOT_XS):
                if stage == len(SNAPSHOT_XS) - 1 and sector != 0:
                    continue
                state = initial[ion] if stage < 2 else prepared[ion] if stage == 2 else reduced[ion]
                if previous is not None:
                    ax.plot([X(previous) + radius + .035, X(x) - radius - .035],
                            [y, y], color=wire_color(sector), lw=RAIL_WIDTH, zorder=1)
                branches = None
                if stage >= 3:
                    direction = reduced[ion] / np.linalg.norm(reduced[ion])
                    branches = (direction, -direction)
                draw_bloch_icon(ax, (X(x), y), radius, sector=sector, state=state,
                                active=sector == OCCUPIED_SECTORS[ion][stage],
                                branches=branches)
                previous = x
            if sector != 0:
                ax.plot([X(previous) + radius + .035, X(4.99)], [y, y],
                        color=wire_color(sector), lw=RAIL_WIDTH, zorder=1)

        # Circuit boxes identify U1 and U2 as operators; their labels omit hats.
        for y in ys:
            ax.add_patch(box(
                1.775, y - .145, .43, .29,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor="white", edgecolor="none", zorder=9,
            ))
            text(1.99, y, rf"$U_{ion + 1}$", size=6.7)
        for upper, lower in zip(ys[:-1], ys[1:]):
            text(1.99, (upper + lower) / 2, r"$\oplus$", size=6.0)

        # Horizontal departure followed by an upward bend into each output.
        gradient_arrow(ax, [(X(4.99), ys[1]), (X(5.70), ys[1]),
                           (X(6.06), ys[0] - .35), (X(6.24), ys[0] - .08)],
                       wire_color(1), wire_color(0), width=RAIL_WIDTH)
        gradient_arrow(ax, [(X(4.99), ys[2]), (X(6.40), ys[2]),
                           (X(6.43), ys[0] - .65), (X(6.43), ys[0] - .245)],
                       wire_color(2), wire_color(0), width=RAIL_WIDTH)
        text(6.17, ys[2] - .16, "QEC", color=RECOVERY, size=6.5)

        if ion_labels:
            brace_x = X(SNAPSHOT_XS[0]) - ICON_RADII[0] - .07
            curly_brace(ax, brace_x, ys[-1] - ICON_RADII[-1], ys[0] + ICON_RADII[0], .14, "#192a3a")
            ax.text(brace_x - .2, ys[1], f"Ion {ion + 1}", color="#192a3a", fontsize=6.8,
                    ha="right", va="center", zorder=20)

    # Ion 1: a memory error, then a second error during XX. Ion 2: one error
    # later inside XX. Their x positions explicitly stagger the gate errors.
    for x, upper, lower, color, side in (
        (.70, RAIL_YS[0][0], RAIL_YS[0][1], ERROR_COLORS[0], 1),
        (3.43, RAIL_YS[0][1], RAIL_YS[0][2], ERROR_COLORS[1], 1),
        (3.87, RAIL_YS[1][0], RAIL_YS[1][1], ERROR_COLORS[0], 1),
    ):
        ax.plot(X(x), lower, "o", color=color, ms=2.0, zorder=10)
        lightning_bolt(ax, (X(x), upper - .03), (X(x), lower + .02), color)
        text(x + side * .21, (upper + lower) / 2 + .02, r"$\hat{\mathcal{E}}$", size=7.0,
             **error_label_style(color))

    # Paired curvy links denote entanglement of the joint state after recovery.
    # Local Bloch vectors alone do not encode these correlations.
    braided_entanglement(ax, RAIL_YS[0][0], RAIL_YS[1][0], x=float(X(6.53)))

    # Full operation borders sit above the rails. White label pads remain
    # borderless, so each stack reads as one continuous outlined gate.
    for x, y, width, height in gate_bounds:
        ax.add_patch(box(
            x, y, width, height,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="none", edgecolor=GATE, linewidth=.9, zorder=12,
        ))
