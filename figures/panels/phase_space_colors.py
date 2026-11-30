"""Colours and time-ordered line collections for the phase-space trajectories of the 11 collective
motional states M = m_1 + m_2 in {-5, ..., +5}: CMasher 'guppy' colours per M, and segments drawn in
time order with an alpha ramp so that later segments overlay earlier ones.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cmasher as cmr
from matplotlib.collections import LineCollection
import numpy as np


M_VALUES: List[int] = list(range(-5, 6))


def get_guppy_colors(m_values: List[int]) -> Dict[int, Tuple[float, ...]]:
    """Map discrete M values to colors along the CMasher guppy colormap."""
    u_vals = np.linspace(0.05, 0.95, len(m_values))
    return {m_val: cmr.guppy(u) for m_val, u in zip(m_values, u_vals)}


def build_time_ordered_line_collection(
    trajectories: Dict[int, Dict[str, np.ndarray]],
    m_subset: List[int],
    m_colors: Dict[int, Tuple[float, ...]],
    lw: float = 1.1,
    alpha_min: float = 0.08,
    alpha_max: float = 1.0,
) -> LineCollection:
    """Construct a LineCollection where segments across all curves are rendered in time order.

    Drawing chronologically ensures that the most recent (large t, high alpha)
    trajectory segments are drawn on top of earlier segments where loops overlap.
    """
    first_m = m_subset[0]
    n_pts = len(trajectories[first_m]["t"])
    t = trajectories[first_m]["t"]

    segs = []
    cols = []
    for k in range(n_pts - 1):
        s = (t[k] - t[0]) / (t[-1] - t[0])
        alpha_val = alpha_min + (alpha_max - alpha_min) * s
        for m_val in m_subset:
            x0 = trajectories[m_val]["x"][k]
            p0 = trajectories[m_val]["p"][k]
            x1 = trajectories[m_val]["x"][k + 1]
            p1 = trajectories[m_val]["p"][k + 1]
            base_rgb = list(m_colors[m_val][:3])
            segs.append([[x0, p0], [x1, p1]])
            cols.append(base_rgb + [alpha_val])

    return LineCollection(segs, colors=cols, linewidths=lw, capstyle="round")
