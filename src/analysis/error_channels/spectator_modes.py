"""Analytic thermal Debye–Waller error of the spin-cat Bell gate.

Evaluate the diagonal closed-gate unitary and recovery matrix elements in a
thermal Fock sum. No time propagation, motional simulation, or sampling is
needed. The shared spectator occupation gives common force noise on the ions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import eval_laguerre, i0

from config.motional import COM_FREQUENCY_HZ, STRETCH_FREQUENCY_HZ, lamb_dicke_parameter
from src.data.loader import load_experiment
from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_recovery

FIGURE_ID = "supplement.bell_state_budget_table"
SCENARIOS = ("raw", "error_corrected", "error_detected")
ROOT = Path(__file__).resolve().parents[3]
WAVELENGTH_M = 860e-9


def thermal_distribution(nbar: float, n_max: int = 48) -> tuple[np.ndarray, float]:
    """Geometric Fock weights with an explicit bound on the omitted mass."""
    if not np.isfinite(nbar) or nbar < 0 or n_max < 1:
        raise ValueError("Require a nonnegative thermal occupation and positive cutoff")
    q = nbar / (1 + nbar)
    tail = float(q**(n_max + 1))
    if tail > 1e-30:
        raise ValueError("Thermal tail too large; increase n_max")
    weights = (1 - q) * q**np.arange(n_max + 1)
    return weights / weights.sum(), tail


def mean_laguerre_squared(nbar: float, eta_squared: float) -> float:
    """Exact thermal <L_n(x)^2> = exp(-2*x*nbar)*I0(2*x*sqrt(nbar*(nbar+1)))."""
    if any(not np.isfinite(x) or x < 0 for x in (nbar, eta_squared)):
        raise ValueError("Occupation and eta squared must be nonnegative and finite")
    return float(np.exp(-2 * eta_squared * nbar) *
                 i0(2 * eta_squared * np.sqrt(nbar * (nbar + 1))))


def closed_gate_errors(phase_errors_rad, weights, *, gate_mode="com") -> dict:
    """Thermal sum of exact closed-gate amplitudes and all nine QEC outcomes.

    U_n U_ideal† = exp[-i*delta_phi_n*(Jz1 +/- Jz2)^2]. Its diagonal entries
    are evaluated algebraically. The ideal initial state is |+5/2>_x on each
    ion; the target includes the ideal pi/2 geometric phase. Detection pools
    accepted probability across the mixture before normalizing.
    """
    phases, weights = np.asarray(phase_errors_rad, float), np.asarray(weights, float)
    if (phases.ndim != 1 or weights.shape != phases.shape or
            not np.all(np.isfinite([phases, weights])) or np.any(weights < 0) or
            not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12)):
        raise ValueError("Require finite phase errors and normalized nonnegative weights")
    if gate_mode not in ("com", "stretch"):
        raise ValueError("Gate mode must be com or stretch")
    code, _ = spin_cat_recovery()
    initial = np.kron(code[:, 0], code[:, 0])
    z = 2.5 - np.arange(6)
    collective = np.repeat(z, 6) + (1 if gate_mode == "com" else -1) * np.tile(z, 6)
    target = initial * np.exp(-.5j * np.pi * collective**2)
    amplitudes = (target[:, None] * np.exp(-1j * collective[:, None]**2 * phases[None, :]) *
                  np.sqrt(weights)[None, :])
    metrics = analyze_spin_cat_purification(amplitudes, target)
    acceptance = 1 - metrics["erasure_probability"]
    return dict(raw=metrics["infidelity"], error_corrected=metrics["error_corrected_infidelity"],
        error_detected=metrics["postselected_infidelity"], rejection_probability=metrics["erasure_probability"],
        acceptance_probability=acceptance,
        unflagged_probability=acceptance * metrics["postselected_infidelity"],
        qec_recovered_trace=metrics["qec_recovered_trace"],
        qec_error_by_syndrome=metrics["qec_error_by_syndrome"])


def thermal_spectator_errors(nbar: float, eta_squared: float, *, gate_mode="com",
                            force_scale=None, n_max=48) -> dict:
    """Average spectator-induced geometric phase errors at one fixed gain.

    The vacuum factor exp(-eta²/2) is absorbed into the ground-state force
    calibration. Set the gain so that the nominal mean geometric phase is
    pi/2: A² <L_n(eta²)^2> = 1. Use this SAME gain for raw, QEC, detection,
    and temperature-uncertainty excursions; there are no separate optima.
    """
    mean_squared = mean_laguerre_squared(nbar, eta_squared)
    scale = 1 / np.sqrt(mean_squared) if force_scale is None else float(force_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Force scale must be positive and finite")
    weights, tail = thermal_distribution(nbar, n_max)
    laguerre = eval_laguerre(np.arange(n_max + 1), eta_squared)
    phase_errors = .5 * np.pi * (scale**2 * laguerre**2 - 1)
    return dict(metrics=closed_gate_errors(phase_errors, weights, gate_mode=gate_mode),
        nbar=nbar, eta_squared=eta_squared, force_scale_relative_to_vacuum=scale,
        mean_laguerre_squared=mean_squared,
        mean_debye_waller=float(np.exp(-eta_squared * (nbar + .5))),
        mean_debye_waller_squared=float(np.exp(-eta_squared) * mean_squared),
        mean_phase_error_rad=float(weights @ phase_errors),
        thermal_tail_probability=tail, n_max=n_max, thermal_weights=weights.tolist(),
        phase_errors_rad=phase_errors.tolist())


def spectator_eta_squared() -> dict:
    """Squared axial Lamb-Dicke parameters of the COM and stretch modes (config.motional)."""
    eta_com = lamb_dicke_parameter(WAVELENGTH_M)
    return dict(com=eta_com**2, stretch=eta_com**2 * COM_FREQUENCY_HZ / STRETCH_FREQUENCY_HZ)


def analyze_logical_gate_spectators(figure_id=FIGURE_ID) -> dict:
    """Use the both-mode-cooled calibrations plotted in fig_sideband_thermometry."""
    thermometry = {}
    for mode, rid in (("com", 106521), ("stretch", 106522)):
        run = load_experiment(rid, figure_id=figure_id)
        prefix = "thermometry.SidebandThermometry."
        if (run.params[prefix + "state_prep_mode"] != "SB2" or
                run.params[prefix + "num_ions"] != 2 or run.params[prefix + "mode"].lower() != mode):
            raise ValueError("Require two-ion, both-mode-cooled thermometry")
        fit = run.analysis_results
        thermometry[mode] = dict(rid=rid, nbar=float(fit["thermal_n_bar"]),
            nbar_uncertainty=float(fit["thermal_n_bar_error"]),
            temperature_K=float(fit["temperature"]), temperature_uncertainty_K=float(fit["temperature_error"]),
            reduced_chi_squared=float(fit["thermal_reduced_chi2"]), state_prep="SB2",
            fit_model="Single thermal fit, thermal_n_bar (same as canonical n_bar)",
            source_hdf5_sha256=hashlib.sha256(Path(run.file_path).read_bytes()).hexdigest())
    eta_squared = spectator_eta_squared()
    cases = {}
    for gate_mode, spectator in (("com", "stretch"), ("stretch", "com")):
        measurement = thermometry[spectator]
        nbar, error = measurement["nbar"], measurement["nbar_uncertainty"]
        nominal = thermal_spectator_errors(nbar, eta_squared[spectator], gate_mode=gate_mode)
        scale = nominal["force_scale_relative_to_vacuum"]
        excursions = [thermal_spectator_errors(max(0., nb), eta_squared[spectator],
            gate_mode=gate_mode, force_scale=scale)["metrics"] for nb in (nbar-error, nbar+error)]
        scenarios = {}
        for name in SCENARIOS:
            value = nominal["metrics"][name]
            low, high = min(value, *(e[name] for e in excursions)), max(value, *(e[name] for e in excursions))
            scenarios[name] = dict(infidelity=value, uncertainty=[value-low, high-value],
                                    kind="analytic_thermal_average")
        refined = thermal_spectator_errors(nbar, eta_squared[spectator], gate_mode=gate_mode,
                                           force_scale=scale, n_max=96)
        cases[gate_mode] = dict(gate_mode=gate_mode, spectator_mode=spectator,
            thermometry_rid=measurement["rid"], nbar_uncertainty=error, **nominal,
            scenarios=scenarios, uncertainty_excursions=excursions,
            cutoff_refinement=dict(n_max=96, thermal_tail_probability=refined["thermal_tail_probability"],
                absolute_changes={s: abs(refined["metrics"][s]-nominal["metrics"][s]) for s in SCENARIOS}))
    return dict(schema_version=1, figure_id=FIGURE_ID, primary_case="com", cases=cases,
        scope="Analytic axial spectator Debye–Waller contribution to logical Bell-state infidelity",
        thermometry=thermometry,
        geometry=dict(wavelength_m=WAVELENGTH_M, effective_wavevector_factor=float(np.sqrt(2)),
            number_of_ions=2, com_frequency_hz=COM_FREQUENCY_HZ, stretch_frequency_hz=STRETCH_FREQUENCY_HZ,
            eta_squared=eta_squared, source="config.motional.lamb_dicke_parameter"),
        equations=dict(thermal="p_n=nbar^n/(1+nbar)^(n+1)",
            debye_waller="D_n=exp(-eta²/2)*L_n(eta²)",
            calibration="A=<L_n(eta²)^2>^(-1/2); mean geometric phase = pi/2",
            mean_squared_laguerre="<L_n(x)^2>=exp(-2*x*nbar)*I0(2*x*sqrt(nbar*(nbar+1)))",
            error_unitary="exp[-i*pi/2*(A²*L_n(eta²)^2-1)*(Jz1 +/- Jz2)^2]",
            detection="Sum thermal wrong-code probabilities / sum thermal acceptance probabilities"),
        assumptions=[
            "Primary budget is the COM gate, with the cooled axial stretch mode as its spectator (RID 106522). The reciprocal stretch-gate case uses COM thermometry (RID 106521) and is retained only as a comparison; do not add it to the COM-gate row.",
            "The effective Raman wavevector is axial, so radial spectator couplings vanish in this model. Finite radial projection needs separate Lamb–Dicke factors and temperatures; it is not quantified by these axial calibrations.",
            "Use the single-thermal both-mode-cooled fits. Poorly resolved double-thermal hot fractions are not substituted. The fitted mean occupations are used directly; archived temperatures are retained for provenance rather than reconverting them with a different frequency.",
            "Each mode's occupation is shared by both ions and fixed during a gate. Its Debye–Waller factor multiplies both force amplitudes coherently, so the geometric phase scales as D_n². No independent-ion noise approximation is used.",
            "Mean suppression, including the vacuum factor exp(-eta²/2), is calibrated out. One nominal mean-phase calibration is used for raw, ideal QEC, and postselection; the gain is held fixed under nbar +/-1-sigma excursions. No per-treatment optimization is performed.",
            "The intended linear-LD phase-space trajectory closes for every multiplicative spectator factor. This calculation is an algebraic thermal sum of the closed unitary, with no numerical propagation or motional simulation.",
            "Ideal local phase-fixed CPTP recovery of I, Jz, Jz² retains all nine syndrome pairs. Detection pools accepted shots before normalization. Recovery-operation noise and imperfect flags are excluded.",
            "This is spectator modulation only. Finite temperature of the driven mode, nonlinear LD dynamics, heating, off-resonant spectator excitation, mode-frequency drift and pulse-shape imperfections are separate effects; no active-mode thermal term is added here.",
            "Uncertainties are excursions from the measured spectator occupation +/-1 sigma with fixed nominal gain. Geometry, calibration-transfer and cooling-distribution systematics are not included. Missing channels and overlaps still preclude a budget total.",
        ],
        implementation_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), ROOT / "src/simulation/spin_cat_code.py", ROOT / "config/motional.py")})
