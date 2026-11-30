"""State-dependent displacement rate versus D5/2 m_J from RSB/BSB sideband fits.

Each RID prepares one m_J state (two ions, sideband-cooled) and fits the
red/blue sideband flops versus pulse time for the coherent-state displacement
rate. The fit returns |alpha|/t only, so the sign is taken from m_J.
"""

from dataclasses import dataclass

import numpy as np

from src.data.loader import load_experiment

FIGURE_ID = "main.fig_logical_overview"
RIDS = (99057, 99060, 99061, 99062, 99063, 99064)
TRANSITION_M_J = {"M52": -2.5, "M32": -1.5, "M12": -.5, "P12": .5, "P32": 1.5, "P52": 2.5}


@dataclass(frozen=True)
class MjDisplacementRates:
    rids: np.ndarray
    m_j: np.ndarray
    rate: np.ndarray  # signed, s^-1
    err: np.ndarray
    slope: float  # weighted fit through the origin, s^-1 per unit m_J
    slope_err: float


def load_mj_displacement_rates() -> MjDisplacementRates:
    rows = []
    for rid in RIDS:
        run = load_experiment(rid, figure_id=FIGURE_ID)
        (override,) = [v for k, v in run.raw_overrides.items() if k.endswith(".transition")]
        m_j = TRANSITION_M_J[override[0]["value"]]
        rows.append((rid, m_j, np.sign(m_j)*run.analysis_results["displacement_rate"],
                     run.analysis_results["displacement_rate_err"]))
    rids, m_j, rate, err = (np.array(col, dtype=float) for col in zip(*rows))
    order = np.argsort(m_j)
    rids, m_j, rate, err = rids[order].astype(int), m_j[order], rate[order], err[order]
    weights = 1/err**2
    slope = np.sum(weights*m_j*rate)/np.sum(weights*m_j**2)
    return MjDisplacementRates(rids, m_j, rate, err, slope, 1/np.sqrt(np.sum(weights*m_j**2)))

