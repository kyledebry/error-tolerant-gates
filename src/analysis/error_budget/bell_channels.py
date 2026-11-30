"""Isolated error channels of the two-ion logical Bell state (spin-5/2 cat code).

Each channel gives the Bell-state infidelity without recovery ("raw"), after ideal local
phase-fixed recovery of the I, Jz and Jz² syndromes ("error_corrected"), and conditional
on accepting only the code space ("error_detected"). The first-order sum of the isolated
channels is a qualified prediction; cross terms and recovery-operation errors are not included.
"""

from __future__ import annotations

import numpy as np

from src.simulation.spin_cat_code import (
    analyze_spin_cat_purification,
    spin_cat_bell_target as bell_target,
    spin_cat_recovery,
)

SCENARIOS = ("raw", "error_corrected", "error_detected")


def state_errors(rho: np.ndarray, target: np.ndarray | None = None) -> dict:
    """Unconditional raw/QEC errors and normalized accepted-shot error of a two-ion density matrix.

    Recovery never renormalizes away leakage or discards a syndrome.
    """
    target = bell_target() if target is None else target
    code, kraus = spin_cat_recovery()
    c2 = np.kron(code, code)
    logical_target = c2.conj().T @ target
    if not np.isclose(np.vdot(logical_target, logical_target).real, 1.0, atol=1e-8):
        raise ValueError("Reference target must lie in the spin-cat code")
    rho_l = c2.conj().T @ rho @ c2
    survival = float(np.trace(rho_l).real)
    fidelity = float(np.vdot(target, rho @ target).real)
    recovered = np.zeros((4, 4), dtype=complex)
    for k1 in kraus:
        for k2 in kraus:
            k = np.kron(k1, k2)
            recovered += k @ rho @ k.conj().T
    f_qec = float(np.vdot(logical_target, recovered @ logical_target).real)
    # Project onto orthogonal logical directions to avoid subtracting nearly
    # unit fidelities for the tiny conditional error.
    p_wrong = np.eye(4) - np.outer(logical_target, logical_target.conj())
    wrong = max(0.0, float(np.trace(p_wrong @ rho_l).real))
    return dict(raw=float(np.clip(1.0 - fidelity, 0, 1)),
                error_corrected=float(np.clip(1.0 - f_qec, 0, 1)),
                error_detected=float(np.clip(wrong / survival, 0, 1)) if survival > 0 else None,
                rejection_probability=float(np.clip(1.0 - survival, 0, 1)))


def gaussian_jz2_errors(sigma_rad: float) -> dict:
    """Exact common, quasistatic Gaussian local Jz² angle noise on a Bell state."""
    if sigma_rad < 0:
        raise ValueError("Angle width must be nonnegative")
    m = np.linspace(2.5, -2.5, 6)
    q = np.repeat(m**2, 6) + np.tile(m**2, 6)
    psi = bell_target()
    rho = np.outer(psi, psi.conj()) * np.exp(-0.5 * sigma_rad**2 * (q[:, None] - q)**2)
    return state_errors(rho)


def spin_dephasing_errors(gamma_s_inv: float, duration_s: float, *,
                          spatial_model="independent", quadrature_order=32) -> dict:
    """Echo-calibrated exp[-gamma*t*(m-n)²] channel, with stable tiny errors.

    Gaussian phase purification evaluates raw/QEC/detected probabilities without
    subtracting from one. Each ion's phase variance is 2*gamma*t in either spatial model.
    """
    if any(not np.isfinite(v) or v < 0 for v in (gamma_s_inv, duration_s)):
        raise ValueError("Dephasing rate and duration must be finite and nonnegative")
    if spatial_model not in ("independent", "common"):
        raise ValueError("Spatial model must be independent or common")
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
    angles = 2*np.sqrt(gamma_s_inv*duration_s)*nodes
    m = np.linspace(2.5, -2.5, 6)
    z1, z2 = np.repeat(m, 6), np.tile(m, 6)
    if spatial_model == "independent":
        phase = (z1[:, None]*np.repeat(angles, quadrature_order)[None, :] +
                 z2[:, None]*np.tile(angles, quadrature_order)[None, :])
        probabilities = np.repeat(weights, quadrature_order)*np.tile(weights, quadrature_order)/np.pi
    else:
        phase = (z1+z2)[:, None]*angles[None, :]
        probabilities = weights/np.sqrt(np.pi)
    target = bell_target()
    amplitudes = target[:, None]*np.exp(-1j*phase)*np.sqrt(probabilities)[None, :]
    metrics = analyze_spin_cat_purification(amplitudes, target)
    return dict(raw=metrics["infidelity"], error_corrected=metrics["error_corrected_infidelity"],
        error_detected=metrics["postselected_infidelity"],
        rejection_probability=metrics["erasure_probability"],
        qec_recovered_trace=metrics["qec_recovered_trace"])


def metric(value=None, uncertainty=None, *, kind="estimate") -> dict:
    """One scenario of a budget row; ``uncertainty`` is symmetric, [low, high] or None."""
    return dict(infidelity=value, uncertainty=uncertainty, kind=kind)


def row(key, label, values, **extra) -> dict:
    return dict(key=key, label=label, scenarios=values, **extra)


def propagate(function, value, error) -> dict:
    """Scenarios of ``function`` at ``value``, with the range spanned by ``value`` +/- ``error``."""
    center, hi, lo = function(value), function(value + error), function(max(0, value - error))
    return {s: metric(center[s], [center[s]-min(center[s], hi[s], lo[s]),
                                  max(center[s], hi[s], lo[s])-center[s]]) for s in SCENARIOS}


def excursion_metrics(center: dict, excursions, keys=None) -> dict:
    """Scenarios from a central result and its excursions (lowest and highest give the range)."""
    keys = keys or dict(zip(SCENARIOS, SCENARIOS))
    values = {}
    for s, k in keys.items():
        v = center[k]
        xs = [x[k] for x in excursions]
        values[s] = metric(v, [v - min(v, *xs), max(v, *xs) - v])
    return values


def predict_logical_gate_errors(components: list[dict]) -> dict:
    """First-order allocation sum; no independence or closure claim is implied.

    Uncertainties are the linear sum of the available excursions (channel
    covariances are unknown): a partial sensitivity range, not a confidence interval.
    """
    values = {}
    for scenario in SCENARIOS:
        metrics = [r["scenarios"][scenario] for r in components]
        if not metrics or any(m["infidelity"] is None for m in metrics):
            values[scenario] = metric()
            continue
        uncertainty = np.zeros(2)
        for m in metrics:
            if m["uncertainty"] is not None:
                uncertainty += np.asarray(m["uncertainty"], dtype=float)
        values[scenario] = metric(float(sum(m["infidelity"] for m in metrics)), uncertainty.tolist(),
                                  kind="first_order_prediction")
    return row("predicted", "Predicted Bell-state error", values, sources=[r["key"] for r in components])


def static_illumination_errors(areas_rad, half_differences, force_scale: float = 1.0) -> dict:
    """Bell-state errors from a static intensity difference between the ions, light shift and force together.

    Ion 1 sees (1 + h_b) and ion 2 (1 - h_b) of beam b's mean intensity. The common part of each beam's
    tensor light shift is compensated, leaving exp(-/+ i (a_0 h_0 + a_1 h_1) Jz^2) on the two ions, with a_b the
    beam's total Jz^2 area (gate plus compensation). The force on ion i scales as sqrt((1 +/- h_0)(1 +/- h_1)),
    so the geometric phase is (pi/2)(g_1 z_1 + g_2 z_2)^2 (the same model as the SSB budget). A negative h_1
    puts the brighter ion of beam 1 opposite to that of beam 0.
    """
    (a0, a1), (h0, h1) = areas_rad, half_differences
    code, _ = spin_cat_recovery()
    psi_init = np.kron(code[:, 0], code[:, 0])
    m = np.linspace(2.5, -2.5, 6)
    z1, z2 = np.repeat(m, 6), np.tile(m, 6)
    light = (a0*h0 + a1*h1) * (z1**2 - z2**2)
    g1, g2 = np.sqrt((1+h0)*(1+h1)), np.sqrt((1-h0)*(1-h1))
    force = 0.5*np.pi*force_scale**2*(g1*z1 + g2*z2)**2
    psi = np.exp(-1j*(light + force))*psi_init
    target = np.exp(-0.5j*np.pi*(z1+z2)**2)*psi_init  # clean unitary fixes the Bell phase convention
    return state_errors(np.outer(psi, psi.conj()), target)


def illumination_half_differences(calibration: dict) -> tuple:
    """Per-beam half-differences h_b and errors from the fractional differences delta_b = 2h/(1 - h)."""
    h = [calibration[f"delta{b}"]/(2 + calibration[f"delta{b}"]) for b in (1, 2)]
    dh = [2*calibration[f"delta{b}_err"]/(2 + calibration[f"delta{b}"])**2 for b in (1, 2)]
    return h, dh


def unequal_illumination_metrics(areas_rad, half_differences, errors, force_scale: float = 1.0) -> tuple:
    """Value, range and both sign cases of the static-illumination error.

    Which ion is brighter in each beam is unknown, so the value is the mean of the same-ion and opposite-ion
    cases at the central half-differences; the range runs from the opposite-ion case at -1 sigma to the same-ion
    case at +1 sigma (both half-differences moved together), as in the SSB budget.
    """
    h, dh = np.asarray(half_differences, float), np.asarray(errors, float)
    case = lambda k, sign: static_illumination_errors(
        areas_rad, (max(0.0, h[0] + k*dh[0]), sign*max(0.0, h[1] + k*dh[1])), force_scale)
    same = {k: case(k, 1) for k in (0, -1, 1)}
    opposite = {k: case(k, -1) for k in (0, -1, 1)}
    values = {}
    for s in SCENARIOS:
        v = 0.5*(same[0][s] + opposite[0][s])
        lo = min(x[s] for x in opposite.values())
        hi = max(x[s] for x in same.values())
        values[s] = metric(v, [max(0.0, v - lo), max(0.0, hi - v)],
                           kind="ideal_limit" if s == "error_detected" else "calibrated_estimate")
    return values, dict(same_ion=same[0], opposite_ions=opposite[0])


def unequal_illumination_row(calibration: dict, areas_rad) -> dict:
    """Budget row for the static illumination difference at the given total beam areas (light shift and force).

    ``calibration`` holds the fractional beam differences delta1, delta2 (and errors) and the
    retuned force scale ``optimal_rabi_scale_raw`` (src.analysis.error_channels.unequal_illumination).
    """
    h, dh = illumination_half_differences(calibration)
    values, cases = unequal_illumination_metrics(areas_rad, h, dh, calibration["optimal_rabi_scale_raw"])
    return row("unequal_illumination", "Unequal illumination", values, sign_cases=cases,
               half_differences=list(h), half_difference_errors=list(dh), areas_rad=list(map(float, areas_rad)),
               rejection_probability=0.5*(cases["same_ion"]["rejection_probability"]
                                          + cases["opposite_ions"]["rejection_probability"]))
