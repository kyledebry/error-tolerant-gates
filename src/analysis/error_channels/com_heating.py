"""COM electric-field heating of the echoed logical entangling gate.

Heating Γ(D[a] + D[a†]) during the closed echoed spin-dependent-force trajectory α(t)
traces out to collective Gaussian spin dephasing, ρ_MN → ρ_MN exp[-Γ I (M-N)²] with
I = ∫|α(t)|² dt (M = m1 + m2). The exposure I of the first-order Lamb-Dicke force,
calibrated to the ideal geometric phase, comes from Julia
``GateSimulation.com_heating_geometry`` (``julia/com_heating_channel.jl``). The rate Γ is
the slope of the COM mean occupation after a variable delay, RID 108996 (9 Oct 2026). The
phase-fixed spin-cat code is recovered with all nine QEC syndrome pairs; tiny errors are
evaluated as orthogonal-state norms (Gauss-Hermite purification).
"""

from __future__ import annotations

import numpy as np

from src.data.loader import load_experiment
from src.simulation.julia_bridge import GATE_SIMULATION_SOURCES, cached_simulation, get_julia_session, julia_source_digest
from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_bell_target

COM_HEATING_RID = 108996
GEOMETRY_MODEL = "rid-full-ld1-balanced-heating-phase-fixed-exact-timing"


def fit_com_heating_rate(rid: int = COM_HEATING_RID, figure_id=None) -> dict:
    """Weighted straight-line fit n̄(t) = Γ t + n̄0 to the in-run sideband thermometry of ``rid``.

    ``n_bar`` and ``n_bar_error`` are the run's own red/blue-sideband fits at each delay.
    Returns Γ and its standard error (quanta/s), the intercept and χ².
    """
    run = load_experiment(rid, figure_id=figure_id)
    delays = np.asarray(run.axes["sideband_cooling_scan.SidebandCoolingScan.delay_time"], dtype=float)
    n_bar = np.asarray(run.channels["n_bar"], dtype=float)
    sigma = np.asarray(run.channels["n_bar_error"], dtype=float)
    design = np.column_stack([delays, np.ones_like(delays)]) / sigma[:, None]
    covariance = np.linalg.inv(design.T @ design)
    rate, intercept = covariance @ design.T @ (n_bar / sigma)
    chi2 = float(np.sum(((n_bar - rate * delays - intercept) / sigma) ** 2))
    return dict(rid=int(rid), heating_rate_quanta_s=float(rate),
                heating_rate_err_quanta_s=float(np.sqrt(covariance[0, 0])),
                intercept=float(intercept), intercept_err=float(np.sqrt(covariance[1, 1])),
                chi2=chi2, dof=len(delays) - 2)


def _heating_metrics(metrics):
    return dict(raw_fidelity=metrics["fidelity"], raw_infidelity=metrics["infidelity"],
        postselected_fidelity=1-metrics["postselected_infidelity"],
        postselected_infidelity=metrics["postselected_infidelity"],
        error_corrected_fidelity=metrics["error_corrected_fidelity"],
        error_corrected_infidelity=metrics["error_corrected_infidelity"],
        logical_population=1-metrics["erasure_probability"],
        erasure_fraction=metrics["erasure_probability"],
        qec_recovered_trace=metrics["qec_recovered_trace"])


def heating_channel(exponent: float, *, quadrature_order=32):
    """ρ_MN → exp[-exponent (M-N)²]ρ_MN, with Var(θ)=2*exponent: (metrics, density matrix).

    Gauss-Hermite nodes purify the classical phase distribution, allowing
    probabilities much smaller than machine epsilon to be evaluated without
    subtracting fidelities from one. The rotation is common to both ions.
    """
    if not np.isfinite(exponent) or exponent < 0:
        raise ValueError("Dephasing exponent must be finite and nonnegative")
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
    theta = 2*np.sqrt(exponent)*nodes
    m = (5-np.arange(6)[:, None]-np.arange(6)[None, :]).ravel()
    target = spin_cat_bell_target()
    amplitudes = target[:, None]*np.exp(-1j*m[:, None]*theta[None, :])
    amplitudes *= np.sqrt(weights/np.sqrt(np.pi))[None, :]
    metrics = _heating_metrics(analyze_spin_cat_purification(amplitudes, target))
    return metrics, amplitudes@amplitudes.conj().T


def com_heating_geometry(pulse_time_s: float, echo_time_s: float, *, ramp_frac=.05, min_det=1.2, max_det=9.,
                         amplitude_advance_s=200e-9, detuning_sign=-1, phase_samples=160001) -> dict:
    """Force calibration and dephasing exposure ∫|α|²dt of the echoed gate (cached Julia integral).

    Two loops of ``pulse_time_s`` separated by ``echo_time_s`` (force-off interval between the
    loop envelopes); first-order LD force including its counter-rotating term, |phase| = π/2.
    """
    from config.motional import COM_FREQUENCY_HZ

    options = dict(t_echo=float(echo_time_s), phase_samples=int(phase_samples), frac_ramp=float(ramp_frac),
                   min_det=float(min_det), max_det=float(max_det), amplitude_advance_s=float(amplitude_advance_s),
                   detuning_sign=int(detuning_sign), com_frequency_hz=float(COM_FREQUENCY_HZ))
    key = dict(model=GEOMETRY_MODEL, pulse_time_s=float(pulse_time_s), options=options,
               julia_sha256=julia_source_digest(*GATE_SIMULATION_SOURCES))

    def compute():
        jl = get_julia_session("COM heating geometry")
        geometry = jl.GateSimulation.com_heating_geometry(float(pulse_time_s), **options)
        return {str(k): float(v) for k, v in geometry.items()}

    return cached_simulation("com_heating_geometry", key, compute)


def mean_loop_heating_row(timing: dict, figure_id=None) -> dict:
    """Bell-budget row: heating-only infidelities at Γ and Γ ± 1σ (range from the excursions)."""
    from src.analysis.error_budget.bell_channels import excursion_metrics, row

    rate = fit_com_heating_rate(figure_id=figure_id)
    geometry = com_heating_geometry(timing["nominal_loop_s"], timing["force_gap_s"])
    gamma, error = rate["heating_rate_quanta_s"], rate["heating_rate_err_quanta_s"]
    runs = [heating_channel(max(0., x) * geometry["dephasing_exposure_s"])[0] for x in (gamma, gamma-error, gamma+error)]
    keys = dict(raw="raw_infidelity", error_corrected="error_corrected_infidelity",
                error_detected="postselected_infidelity")
    return row("heating", "COM heating", excursion_metrics(runs[0], runs[1:], keys),
               heating_calibration=rate, dephasing_exposure_s=geometry["dephasing_exposure_s"])
