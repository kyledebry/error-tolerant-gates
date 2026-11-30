"""Clebsch-Gordan dipole matrices of the D5/2 <-> P3/2 transition for Raman scattering into D5/2.

Used by ``src.analysis.error_channels.d52_returns`` to build the coherent D5/2-return collapse operators.
"""

from typing import Dict

import numpy as np

from src.analysis.calibrations.polarization import clebsch_gordan


def get_clebsch_gordan_matrices() -> Dict[int, np.ndarray]:
    """Construct normalized 4x6 dipole matrices (A_q)_{mu, m} = <5/2, m; 1, q | 3/2, mu>.

    Ordered by:
        m in [-5/2, -3/2, -1/2, +1/2, +3/2, +5/2]
        mu in [-3/2, -1/2, +1/2, +3/2]
        q in [-1, 0, +1]

    Satisfies sum_q A_q A_q^dagger = I_4.
    """
    m_vals = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    mu_vals = [-1.5, -0.5, 0.5, 1.5]
    A = {}
    for q in [-1, 0, 1]:
        mat = np.zeros((4, 6), dtype=float)
        for i_mu, mu in enumerate(mu_vals):
            for i_m, m in enumerate(m_vals):
                mat[i_mu, i_m] = clebsch_gordan(2.5, m, 1.0, float(q), 1.5, mu)
        A[q] = mat
    return A
