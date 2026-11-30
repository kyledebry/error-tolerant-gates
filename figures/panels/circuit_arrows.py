"""Smooth gradient circuit paths with independent solid arrowheads."""

import cmasher as cmr
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
import numpy as np


def gradient_arrow(ax, vertices, start_color, end_color, *, width=.75,
                   head_length=.085, head_width=.040, dash=(1.8, 1.4)):
    """Draw a sampled cubic shaft and an undashed, filled triangular head.

    Gradients follow arc length. Dash lengths and shaft width are in points;
    head dimensions are in data coordinates. A two-point input is straight.
    """
    vertices = np.asarray(vertices, dtype=float)
    t = np.linspace(0, 1, 1201)
    if len(vertices) == 2:
        points = (1-t[:, None])*vertices[0] + t[:, None]*vertices[1]
    else:
        points = ((1-t[:, None])**3*vertices[0]
                  + 3*(1-t[:, None])**2*t[:, None]*vertices[1]
                  + 3*(1-t[:, None])*t[:, None]**2*vertices[2]
                  + t[:, None]**3*vertices[3])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    fractions = (distance[:-1] + distance[1:])/(2*distance[-1])
    start, end = np.asarray(start_color)[:3], np.asarray(end_color)[:3]
    colors = (1-fractions[:, None])*start + fractions[:, None]*end
    keep = distance[1:] <= distance[-1] - .70*head_length
    if dash is not None:
        screen = ax.transData.transform(points) * 72/ax.figure.dpi
        arc_pt = np.r_[0, np.cumsum(np.linalg.norm(np.diff(screen, axis=0), axis=1))]
        keep &= np.mod((arc_pt[:-1] + arc_pt[1:])/2, sum(dash)) < dash[0]
    segments = np.stack([points[:-1], points[1:]], axis=1)
    shaft = LineCollection(segments[keep], colors=colors[keep],
                           linewidths=width, capstyle="round", zorder=10)
    ax.add_collection(shaft)
    tangent = points[-1] - points[-2]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    tip = points[-1]
    base = tip - head_length*tangent
    head = Polygon([tip, base + head_width*normal, base - head_width*normal],
                   closed=True, facecolor=end, edgecolor="none", zorder=11)
    ax.add_patch(head)
    return shaft, head


def braided_entanglement(ax, upper_y, lower_y, *, x=6.53):
    """Draw two tapered gradient strands with alternating depth at crossings.

    The projected separation and depth are sine/cosine quadratures of one
    helix. Back segments are painted first, then front segments cross over
    them directly, behind the spheres. Translucent nested strokes soften
    the strand edges, with an additional fade toward both tapered ends.
    """
    t = np.linspace(0, 1, 2401)
    center_x = x + .27*np.sin(np.pi*t)
    y = upper_y + (lower_y - upper_y)*t
    widths = .12 + 1.05*np.sin(np.pi*t)**.75
    for phase in (1, -1):
        xx = center_x + phase*.055*np.sin(8*np.pi*t)
        depth = phase*np.cos(8*np.pi*t)
        points = np.column_stack([xx, y])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        color_position = .6 + .4*(t if phase == 1 else 1-t)
        colors = cmr.guppy(color_position)[:, :3]
        opacity = (.025 + .40*np.sin(np.pi*t)**.7) * (.93 + .07*depth)
        front = (depth[:-1] + depth[1:]) > 0
        line_widths = (widths[:-1] + widths[1:])/2
        for mask, zorder in ((~front, 2), (front, 2.2)):
            for scale, strength in ((1.8, .12), (1.35, .28), (1.0, 1.0)):
                rgba = np.column_stack([
                    (colors[:-1] + colors[1:])/2,
                    strength*(opacity[:-1] + opacity[1:])/2,
                ])
                ax.add_collection(LineCollection(
                    segments[mask], colors=rgba[mask],
                    linewidths=scale*line_widths[mask], capstyle="butt", zorder=zorder,
                ))
