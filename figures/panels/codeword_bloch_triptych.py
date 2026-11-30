"""Shaded Bloch spheres with 5:3:1 radii, nested grids and circular arrows.

Grid geometry is vector artwork from orthographic projection of spherical
curves; translucent sphere shading is rasterized. Every sector carries the
same logical direction. Guppy colors use the positive signed-m branch.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
import numpy as np

from figures.panels.bloch_sphere import (
    ABS_M, ARROW_COLORS, CENTERS, COLORS, RADII, curved_arrow, draw_bloch,
)

LABEL_COLORS = ARROW_COLORS


def draw_codeword_bloch_triptych(ax):
    """Draw the complete triptych on an existing axes for reuse in Figure 1."""
    ax.set(xlim=(-1.05, 3.52), ylim=(-1.30, 1.55), aspect="equal")
    ax.set_axis_off()

    for sector, (center, radius, color) in enumerate(zip(CENTERS, RADII, COLORS)):
        draw_bloch(ax, center, radius, color, sector=sector)

    # m_X kets on the outermost sphere of each nested set, on pale tiles a fixed
    # gap beyond the rim. The tile is a separate invisible-text bbox so it can be
    # nudged onto the glyph body (the subscript otherwise pulls it low and right).
    for center, radius, abs_m, color, face in zip(CENTERS, RADII, ABS_M, LABEL_COLORS, COLORS):
        m = {2.5: "5/2", 1.5: "3/2", .5: "1/2"}[abs_m]
        tile = dict(boxstyle="round,pad=0.25,rounding_size=0.6", ec="none",
                    fc=0.8*np.ones(3) + 0.2*np.asarray(face[:3]))
        for sign, va in ((1, "bottom"), (-1, "top")):
            x, y = center[0] + (.12 if abs_m == .5 else 0.), center[1] + sign*(radius + .07)
            label = rf"$|{{{'+' if sign > 0 else '-'}}}{m}\rangle_X$"
            ax.text(x - .04, y + .01, label, ha="center", va=va, fontsize=6.0,
                    color="none", bbox=tile, zorder=29)
            ax.text(x, y, label, ha="center", va=va, fontsize=6.0, color=color,
                    zorder=30)

    # Top labels for each sphere using blackboard bold \mathbb{0} and \mathbb{1}.
    # Moved up more with clear vertical separation to ensure no mutual overlap.
    sphere_labels = [
        r"$\alpha |\mathbb{0}\rangle + \beta |\mathbb{1}\rangle$",
        r"$\alpha |\mathcal{E}_1 \mathbb{0}\rangle + \beta |\mathcal{E}_1 \mathbb{1}\rangle$",
        r"$\alpha |\mathcal{E}_2 \mathbb{0}\rangle + \beta |\mathcal{E}_2 \mathbb{1}\rangle$",
    ]
    ax.text(CENTERS[0, 0], 1.30, sphere_labels[0], ha="center", va="bottom",
            fontsize=6.8, color="#111111")
    ax.text(CENTERS[1, 0], 0.96, sphere_labels[1], ha="center", va="bottom",
            fontsize=6.8, color="#111111")
    ax.text(CENTERS[2, 0] + 0.10, 0.70, sphere_labels[2], ha="center", va="bottom",
            fontsize=6.8, color="#111111")

    # Error colors from the opposite side of guppy:
    # m = -5/2 corresponds to light orange (cmr.guppy(0.0) or 0.05)
    # m = -3/2 corresponds to reddish color (cmr.guppy(0.2) or 0.23)
    error_color_1 = cmr.guppy(0.0)   # Light orange (-5/2)
    error_color_2 = cmr.guppy(0.2)   # Reddish (-3/2)
    qec_color = cmr.guppy(1.0)       # Solid teal (+5/2)

    # Errors: adjacent left-to-right sector transitions with \hat{\mathcal{E}} labels
    # in the corresponding error color. Dashed non-Bloch arrows.
    # Shortened on both ends with clean white space buffers matching the QEC arrows.
    s1 = np.array([.80, .69])
    e1 = np.array([1.40, .49])
    pts1 = curved_arrow(ax, s1, e1, .14, error_color_1, width=1.1, linestyle=(0, (1.8, 1.4)))
    mid1 = pts1[int(len(pts1)*0.40)]
    tan1 = pts1[int(len(pts1)*0.40) + 1] - pts1[int(len(pts1)*0.40) - 1]
    norm1 = np.array([-tan1[1], tan1[0]]) / np.linalg.norm(tan1)
    lbl_pos1 = mid1 + 0.050 * norm1
    ax.text(lbl_pos1[0], lbl_pos1[1], r"$\hat{\mathcal{E}}$",
            ha="center", va="bottom", fontsize=7.2, color=error_color_1)

    s2 = np.array([2.36, .35])
    e2 = np.array([2.64, .14])
    pts2 = curved_arrow(ax, s2, e2, .035, error_color_2, width=1.1, linestyle=(0, (1.8, 1.4)))
    mid2 = pts2[len(pts2)//2]
    tan2 = pts2[len(pts2)//2 + 1] - pts2[len(pts2)//2 - 1]
    norm2 = np.array([-tan2[1], tan2[0]]) / np.linalg.norm(tan2)
    lbl_pos2 = mid2 + 0.045 * norm2
    ax.text(lbl_pos2[0], lbl_pos2[1], r"$\hat{\mathcal{E}}$",
            ha="center", va="bottom", fontsize=7.2, color=error_color_2)

    # Each error sector returns directly to the logical sphere via QEC, with white space gaps.
    # Non-Bloch arrows are dashed; solid teal color.
    # Arrow 1 returns from E1 to L.
    curved_arrow(ax, (1.40, -.49), (.80, -.69), .14,
                 qec_color, width=1.1, linestyle=(0, (1.8, 1.4)))
    # Arrow 2 returns from E2 to L, ending more to the right on L and not extending as far down.
    pts_qec2 = curved_arrow(ax, (2.98, -.58), (.55, -.88), .30,
                            qec_color, width=1.1, linestyle=(0, (1.8, 1.4)))

    # Label "QEC" between the two QEC arrows in solid teal color.
    mid_q2 = pts_qec2[len(pts_qec2)//2]
    qec_pos = mid_q2 + np.array([0., -.14])
    ax.text(qec_pos[0], qec_pos[1], "QEC",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=qec_color)

    return ax
