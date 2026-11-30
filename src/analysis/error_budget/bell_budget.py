"""Logical Bell-state error budget and the measured Bell-state benchmark.

The budget is evaluated at one representative loop time, the mean of the loop times of the
raw (RIDs 107615/107616, 47.240 µs) and error-detected (RIDs 112965/112968, 47.620 µs)
acquisitions. All other settings (pulse shape, ramp, compensation angle, beam strengths,
gate-era datasets) are those of the reference gate RID 107669. The pulse timeline and the
beam areas are recomputed at that loop time; each component then follows from its
calibration runs:

* quadrupole_spam: two-ion 729-nm SPAM calibration RID 112428 (src.analysis.error_channels.readout_spam).
* raman_beam_noise: single-ion Jz² Rabi decays RIDs 107226/107228, propagated through the
  gate's total beam areas as common quasistatic Jz² angle noise.
* spin_dephasing: spin-echo dephasing rate from RID 123873 over the logical storage interval.
* d52_decay: D5/2 lifetime (RID 106701) over encoding through decoding.
* spectator_modes: stretch-mode thermometry RID 106522 (analytic Debye-Waller sum).
* scattering_loss: bright-loss rates of RIDs 108363, 108366-108370 at the gate's exposure.
* unequal_illumination: two-ion vs single-ion Jz² Rabi decays (RIDs 107333/107334, 107226/107228).
* mode_drift: trap-frequency scatter of RIDs 66604-66646 (every third run, 3 Apr 2026).
* rf_control: two-ion Ramsey splitting of RID 109002 (Jz² background from RID 109009).

* heating: COM heating rate of RID 108996 through the echoed-trajectory dephasing exposure
  (src.analysis.error_channels.com_heating).
* oold: beyond-Lamb-Dicke propagation of the RID 107669 waveform rebuilt at the mean loop time
  (src.analysis.error_channels.beyond_lamb_dicke).
* d52_returns: D5/2-return Lindblad channel at the scattering rates above (src.analysis.error_channels.d52_returns).
* displacement: interferometer displacement records, data/inputs/beam_path_displacement (src.analysis.error_channels.beam_path_displacement).

These four rows come from Julia simulations, cached under results/simulations/ (src.simulation.julia_bridge).
"""

from __future__ import annotations

import numpy as np

from src.data.disk_cache import disk_cached
from src.analysis.gate_sequence.simulation_timing import retimed_run, run_timing
from src.analysis.error_budget.bell_channels import (
    excursion_metrics,
    gaussian_jz2_errors,
    metric,
    predict_logical_gate_errors,
    propagate,
    row,
    spin_dephasing_errors,
    unequal_illumination_row,
)
from src.data.loader import load_experiment

FIGURE_ID = "supplement.bell_state_budget_table"
REFERENCE_RID = 107669
RAW_POPULATION_RID, RAW_PARITY_RID = 107615, 107616
DETECTED_POPULATION_RID, DETECTED_PARITY_RIDS = 112971, (112965, 112968)
SPIN_DEPHASING_RID = 123873
RF_SPLITTING_RID = 109002
COMPONENTS = ("quadrupole_spam", "raman_beam_noise", "spin_dephasing", "d52_decay", "heating",
              "spectator_modes", "oold", "scattering_loss", "d52_returns", "unequal_illumination",
              "displacement", "mode_drift", "rf_control")


def mean_loop_time_s(figure_id=FIGURE_ID) -> float:
    """Mean of the raw (RID 107616) and error-detected parity (RIDs 112965/112968) loop times."""
    raw = float(load_experiment(RAW_PARITY_RID, figure_id=figure_id)
                .params["logical_qubit_gate.LogicalQubitGate.pulse_time"])
    detected = {float(load_experiment(rid, figure_id=figure_id).params["logical_gate_qec.LogicalGateQEC.pulse_time"])
                for rid in DETECTED_PARITY_RIDS}
    if len(detected) != 1:
        raise ValueError(f"Error-detected parity scans use different loop times: {sorted(detected)}")
    return 0.5 * (raw + detected.pop())


def mean_loop_setup(figure_id=FIGURE_ID) -> tuple[dict, dict]:
    """Pulse timeline and beam areas of the reference gate RID 107669 at the mean loop time."""
    from src.analysis.calibrations.raman_beam_noise import gate_beam_areas

    run = retimed_run(REFERENCE_RID, mean_loop_time_s(figure_id), figure_id=figure_id)
    timing = run_timing(run)
    timing["model"] = "representative mean loop time; other RID 107669 settings retained"
    return timing, gate_beam_areas(run, timing)


def mean_loop_scattering_calibration(areas: dict, figure_id=FIGURE_ID) -> dict:
    """Scattering calibration with the gate case at the mean loop time (beam areas ``areas``)."""
    from src.analysis.error_channels.raman_scattering_loss import branching, scattering_calibration, scattering_case

    calibration = scattering_calibration(figure_id)
    return dict(primary_case="erasure_converted", calibration=calibration, branching=branching(),
                cases=dict(erasure_converted=scattering_case(areas, calibration)))


def quadrupole_spam_row(figure_id=FIGURE_ID) -> dict:
    from src.analysis.error_channels.readout_spam import analyze_logical_gate_spam

    spam = analyze_logical_gate_spam(figure_id=figure_id)
    return row("quadrupole_spam", "729 nm SPAM", spam["scenarios"],
               rejection_probability=spam["preparation_rejection"]["probability"])


def raman_beam_noise_row(areas: dict, figure_id=FIGURE_ID) -> dict:
    from src.analysis.calibrations.raman_beam_noise import fit_raman_area_noise, independent_area_noise

    beams = fit_raman_area_noise(figure_id=figure_id)["beams"]
    noise = independent_area_noise(areas["total_areas_rad"], [b["fractional_area_std"] for b in beams],
                                   [b["fractional_area_std_err"] for b in beams])
    return row("raman_beam_noise", r"Raman $\hat{J}_z^2$ area noise",
               propagate(gaussian_jz2_errors, noise["sigma_angle_rad"], noise["sigma_angle_err_rad"]),
               area_noise=noise)


def spin_dephasing_row(storage_s: float, figure_id=FIGURE_ID) -> dict:
    from src.analysis.calibrations.d52_jz2_quadrupole import fit_spin_echo_pooled

    if not load_experiment(SPIN_DEPHASING_RID, figure_id=figure_id).params["rf_spectroscopy.RFSpectroscopy.spin_echo"]:
        raise ValueError("Spin-dephasing calibration must use spin echo")
    fit = fit_spin_echo_pooled(SPIN_DEPHASING_RID, figure_id=figure_id).to_dict()
    return row("spin_dephasing", "Spin dephasing",
               propagate(lambda g: spin_dephasing_errors(g, storage_s), fit["gamma_s_inv"], fit["gamma_err_s_inv"]),
               gamma_s_inv=fit["gamma_s_inv"], gamma_err_s_inv=fit["gamma_err_s_inv"])


def d52_decay_row(logical_s: float, figure_id=FIGURE_ID) -> dict:
    """Either ion decaying from D5/2 between encoding and decoding is orthogonal loss."""
    from src.analysis.error_channels.raman_scattering_loss import d52_lifetime

    tau, err = d52_lifetime(figure_id)
    value = float(-np.expm1(-2*logical_s/tau))
    error = float(np.exp(-2*logical_s/tau)*2*logical_s/tau**2*err)
    return row("d52_decay", "$D_{5/2}$ decay (gate interval)",
               dict(raw=metric(value, error), error_corrected=metric(value, error),
                    error_detected=metric(0., kind="ideal_limit")), duration_s=logical_s)


def spectator_modes_row(figure_id=FIGURE_ID) -> dict:
    from src.analysis.error_channels.spectator_modes import analyze_logical_gate_spectators

    spectators = analyze_logical_gate_spectators(figure_id=figure_id)
    case = spectators["cases"][spectators["primary_case"]]
    return row("spectator_modes", "Axial spectator Debye–Waller", case["scenarios"],
               rejection_probability=case["metrics"]["rejection_probability"])


def scattering_loss_row(scattering: dict) -> dict:
    """First-order two-ion loss out of the computational manifold; ideal detection rejects it."""
    counts = scattering["cases"][scattering["primary_case"]]["first_order_event_counts"]
    loss = metric(counts["loss"], counts["loss_uncertainty"])
    return row("scattering_loss", "Raman loss / other manifolds",
               dict(raw=loss, error_corrected=dict(loss), error_detected=metric(0., kind="ideal_limit")))


def illumination_row(areas: dict) -> dict:
    from src.analysis.error_channels.unequal_illumination import unequal_illumination_calibration

    return unequal_illumination_row(unequal_illumination_calibration(), areas["total_areas_rad"])


def mode_drift_row(timing: dict, figure_id=FIGURE_ID) -> dict:
    from src.analysis.error_channels.mode_drift import calibrate_force, load_mode_drift_data, simulate_detuning_errors

    stats = load_mode_drift_data(figure_id=figure_id)["statistics"]
    loop, gap = timing["nominal_loop_s"], timing["force_gap_s"]
    force = calibrate_force(t_pulse=loop)
    std, err = stats["std_frequency_hz"], stats["std_err_frequency_hz"]
    runs = [simulate_detuning_errors(x, loop, gap, force) for x in (std, max(0., std - err), std + err)]
    keys = dict(raw="raw_infidelity", error_corrected="error_corrected_infidelity",
                error_detected="error_detected_infidelity")
    return row("mode_drift", "Mode frequency drift", excursion_metrics(runs[0], runs[1:], keys),
               std_frequency_hz=std, std_err_frequency_hz=err)


def rf_control_row(areas: dict, figure_id=FIGURE_ID) -> dict:
    """Opposite detunings +/-Delta_f/2 through the RF sequence at the gate's areas and timing."""
    from src.analysis.calibrations.d52_jz2_quadrupole import fit_two_ion_zeeman_splitting
    from src.analysis.error_channels.rf_detuning import rf_case

    fit = fit_two_ion_zeeman_splitting(RF_SPLITTING_RID, figure_id=figure_id)
    reference = load_experiment(REFERENCE_RID, figure_id=figure_id)
    phases = np.unique(reference.raw_axes["logical_qubit_gate.LogicalQubitGate.analysis_phase"])
    delta, error = fit.delta_f_hz, fit.delta_f_err_hz
    runs = [rf_case([x/2, -x/2], areas, phases) for x in (delta, delta - error, delta + error)]
    return row("rf_control", "RF detuning SPAM", excursion_metrics(runs[0], runs[1:]),
               delta_f_hz=delta, delta_f_err_hz=error)


def simulated_rows(timing: dict, scattering: dict, figure_id=FIGURE_ID) -> dict:
    """Rows of the simulation-backed components (heating, oold, d52_returns, displacement)."""
    from src.analysis.error_channels.com_heating import mean_loop_heating_row
    from src.analysis.error_channels.d52_returns import mean_loop_returns_row
    from src.analysis.error_channels.beam_path_displacement import mean_loop_displacement_row
    from src.analysis.error_channels.beyond_lamb_dicke import mean_loop_oold_row

    return dict(heating=mean_loop_heating_row(timing, figure_id),
                oold=mean_loop_oold_row(timing["nominal_loop_s"], figure_id),
                d52_returns=mean_loop_returns_row(scattering),
                displacement=mean_loop_displacement_row(timing))


@disk_cached()
def bell_state_budget(figure_id=FIGURE_ID) -> dict:
    """Component table of the logical Bell-state budget at the mean loop time.

    Returns ``timing`` (pulse-timeline intervals), ``areas`` (beam areas), ``components``
    (rows with per-scenario ``infidelity`` and ``uncertainty``: a number, [low, high] or None)
    and ``prediction`` (their first-order sum).
    """
    timing, areas = mean_loop_setup(figure_id)
    scattering = mean_loop_scattering_calibration(areas, figure_id)
    rows = dict(quadrupole_spam=quadrupole_spam_row(figure_id),
                raman_beam_noise=raman_beam_noise_row(areas, figure_id),
                spin_dephasing=spin_dephasing_row(timing["storage_s"], figure_id),
                d52_decay=d52_decay_row(timing["logical_s"], figure_id),
                spectator_modes=spectator_modes_row(figure_id),
                scattering_loss=scattering_loss_row(scattering),
                unequal_illumination=illumination_row(areas),
                mode_drift=mode_drift_row(timing, figure_id),
                rf_control=rf_control_row(areas, figure_id),
                **simulated_rows(timing, scattering, figure_id))
    components = [rows[key] for key in COMPONENTS]
    return dict(reference_time_s=timing["nominal_loop_s"], timing=timing, areas=areas, scattering=scattering,
                components=components, prediction=predict_logical_gate_errors(components))


def measured_bell_benchmark(figure_id=FIGURE_ID) -> dict:
    """Measured Bell-state errors: raw (RIDs 107615/107616) and error-detected (RIDs 112971, 112965/112968).

    Raw: F = (P_even + C)/2 from the non-erased populations of RID 107615 and the fitted parity
    contrast of RID 107616. Error-detected: joint maximum-likelihood fit of the populations of
    RID 112971 and the pooled parity scans 112965/112968, with parametric-bootstrap errors
    (the estimator of the main-text entangling-gate figure).
    """
    from src.analysis.calibrations.jz2_erasure import compute_population_from_non_erased
    from src.analysis.benchmarking.parity import fit_parity_scan

    pop = compute_population_from_non_erased(load_experiment(RAW_POPULATION_RID, figure_id=figure_id))
    parity_run = load_experiment(RAW_PARITY_RID, figure_id=figure_id)
    parity = fit_parity_scan(parity_run.analysis_phase_rad, parity_run.parity, parity_run.parity_err, in_radians=True)
    f_raw = 0.5 * (pop.p_pop + parity.amplitude)
    raw_err = 0.5 * float(np.hypot(pop.p_pop_err, parity.amplitude_err))
    fidelity, err_plus, err_minus = detected_bell_fidelity(figure_id)
    return row("measured", "Measured Bell-state error",
               dict(raw=metric(1 - f_raw, raw_err, kind="measurement"),
                    error_corrected=metric(kind="not_applicable"),
                    error_detected=metric(1 - fidelity, [err_plus, err_minus], kind="measurement")))


def detected_bell_fidelity(figure_id=FIGURE_ID, n_boot=1000) -> tuple[float, float, float]:
    """Error-detected Bell fidelity and its (+, -) errors: MLE of RID 112971 with parity scans 112965/112968."""
    from src.analysis.benchmarking.bell_state_fidelity import fit_direct_logical_gate_fidelity

    fit = fit_direct_logical_gate_fidelity(
        load_experiment(DETECTED_POPULATION_RID, figure_id=figure_id),
        [load_experiment(rid, figure_id=figure_id) for rid in DETECTED_PARITY_RIDS], n_boot=n_boot, seed=42)
    return float(fit.fidelity), float(fit.fidelity_err_plus), float(fit.fidelity_err_minus)

