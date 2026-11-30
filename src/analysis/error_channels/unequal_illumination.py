"""Unequal Raman illumination of the two ions in the echoed logical entangling gate.

Each ion sees two Raman beams; ion 1 sees fractional intensities (1 + delta_b) of ion 2's.
The two-photon Rabi ratio is r = sqrt((1 + delta_1)(1 + delta_2)) and the relative asymmetry
epsilon = (r - 1)/(r + 1), so the forces are Omega_0 (1 +/- epsilon). In first-order Lamb-Dicke
the echoed two-loop gate closes for every spin state and accumulates the geometric phase
(pi/2) s^2 (M + epsilon D)^2, with M = z_1 + z_2, D = z_1 - z_2 and s the global force retuning.

The fractional differences come from the extra decay of the two-ion single-beam Jz² Rabi
oscillations (RIDs 107333, 107334) beyond the single-ion decay (RIDs 107226, 107228).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy import optimize

from src.simulation.spin_cat_code import jx_eigenbasis_unitary, spin_matrices

RIDS_SINGLE_ION = (107226, 107228)
RIDS_TWO_ION = (107333, 107334)


def compute_rabi_asymmetry(delta1: float, delta2: float) -> float:
    """Relative two-photon Rabi asymmetry epsilon = (Omega_1 - Omega_2)/(Omega_1 + Omega_2)."""
    r = np.sqrt((1.0 + delta1) * (1.0 + delta2))
    return float((r - 1.0) / (r + 1.0))


def simulate_gate_evolution(epsilon: float, rabi_scale: float = 1.0, j: float = 2.5) -> Dict[str, Any]:
    """Bell-state fidelity, logical-subspace population and postselected fidelity of the echoed gate."""
    _, _, jz = spin_matrices(j)
    u_jx, _ = jx_eigenbasis_unitary(j)
    v_plus, v_minus = u_jx[:, 0], u_jx[:, -1]
    psi0 = np.kron(v_plus, v_plus)
    psi_target = (np.kron(v_plus, v_plus) - 1j * np.kron(v_minus, v_minus)) / np.sqrt(2.0)
    p_l_single = np.outer(v_plus, v_plus.conj()) + np.outer(v_minus, v_minus.conj())
    p_logical_op = np.kron(p_l_single, p_l_single)
    jz_diag = np.diag(jz).real
    z1, z2 = np.repeat(jz_diag, 6), np.tile(jz_diag, 6)
    force_eff = rabi_scale * ((z1 + z2) + epsilon * (z1 - z2))
    phases = 0.5 * np.pi * (force_eff ** 2)
    psi_final = np.exp(-1j * phases) * psi0
    fidelity_raw = float(np.abs(complex(psi_target.conj().T @ psi_final))**2)
    p_logical = float(np.clip(np.real(psi_final.conj().T @ p_logical_op @ psi_final), 0.0, 1.0))
    fidelity_post = float(np.clip(fidelity_raw / p_logical, 0.0, 1.0)) if p_logical > 1e-12 else 0.0
    return dict(fidelity_raw=fidelity_raw, p_logical=p_logical, erasure_prob=float(max(0.0, 1.0 - p_logical)),
                fidelity_post=fidelity_post, infidelity_raw=float(max(0.0, 1.0 - fidelity_raw)),
                infidelity_post=float(max(0.0, 1.0 - fidelity_post)))


def find_optimal_rabi_retuning(epsilon: float, optimize_for: str = "raw") -> Tuple[float, Dict[str, Any]]:
    """Global force scale s* that maximizes the raw ('raw') or postselected ('post') fidelity."""
    key = dict(raw="fidelity_raw", post="fidelity_post")[optimize_for]
    result = optimize.minimize_scalar(lambda s: -simulate_gate_evolution(epsilon, rabi_scale=float(s))[key],
                                      bracket=(0.998, 1.002), tol=1e-12)
    s_opt = float(result.x)
    return s_opt, simulate_gate_evolution(epsilon, rabi_scale=s_opt)


def unequal_illumination_calibration() -> Dict[str, Any]:
    """Fractional beam differences (Jz² Rabi-decay fits) and the raw-fidelity force retuning."""
    from src.analysis.calibrations.jz2_rabi import analyze_jz2_rabi_four_runs

    analysis = analyze_jz2_rabi_four_runs(
        rid_raman0_single=RIDS_SINGLE_ION[0], rid_raman1_single=RIDS_SINGLE_ION[1],
        rid_raman0_two=RIDS_TWO_ION[0], rid_raman1_two=RIDS_TWO_ION[1])
    epsilon = compute_rabi_asymmetry(analysis.delta0, analysis.delta1)
    scale, _ = find_optimal_rabi_retuning(epsilon, optimize_for="raw")
    return dict(delta1=analysis.delta0, delta1_err=analysis.delta0_err,
                delta2=analysis.delta1, delta2_err=analysis.delta1_err,
                epsilon=epsilon, optimal_rabi_scale_raw=scale,
                rids_single=list(RIDS_SINGLE_ION), rids_two_ion=list(RIDS_TWO_ION))
