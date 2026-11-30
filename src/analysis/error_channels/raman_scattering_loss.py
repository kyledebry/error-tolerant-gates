"""First-order Raman scattering allocation from the bright-loss scans RIDs 108363, 108366-108370.

The scans illuminate one ion with both beams simultaneously for time T. Rates already
include both beams: scale by their summed intensity areas, not by an extra factor of two.
A separate factor of two counts the gate's two ions. The natural D5/2 decay (lifetime fit
of RID 106701) is subtracted before the optical rate is transferred to the gate.
"""

from __future__ import annotations

import h5py
import numpy as np

from src.analysis.calibrations.d52_lifetime import analyze_d52_lifetime
from src.analysis.calibrations.raman_scattering import (
    BESPOKE_RIDS,
    BRANCHING_RATIO_DETECTED,
    BRANCHING_RATIO_D52,
    BRANCHING_RATIO_S12,
    BRANCHING_RATIO_D32,
    analyze_raman_scattering,
)
from src.data.loader import load_experiment

FIGURE_ID = "supplement.bell_state_budget_table"
STATE_WEIGHTS = np.array([1, 5, 10, 10, 5, 1], dtype=float) / 32
BRANCHING_D52_ERROR = .0002
BRANCHING_REFERENCE = "https://arxiv.org/abs/0807.2905"
LIFETIME_RID = 106701


def d52_lifetime(figure_id=FIGURE_ID) -> tuple[float, float]:
    """D5/2 lifetime and its error (s): unit-asymptote fit of the single-ion quench scan RID 106701."""
    fit = analyze_d52_lifetime(load_experiment(LIFETIME_RID, figure_id=figure_id),
                               target_discard_delay=None, ion_trials_per_point=20)
    return fit.tau, fit.tau_err


def average_optical_loss_rate(rates, errors, tau_s, tau_error_s) -> dict:
    """Subtract natural shelving decay before scaling the optical contribution.

    The same lifetime is subtracted from every m state, so its error is a
    common covariance, not six independent errors. Fit offsets are SPAM.
    """
    rates, errors = np.asarray(rates, float), np.asarray(errors, float)
    if (rates.shape != (6,) or errors.shape != (6,) or
            not np.all(np.isfinite([rates, errors])) or np.any(errors < 0) or
            not np.isfinite(tau_s) or tau_s <= 0 or
            not np.isfinite(tau_error_s) or tau_error_s < 0):
        raise ValueError("Require six finite rates/errors and a positive lifetime")
    natural = 1 / tau_s
    natural_error = tau_error_s / tau_s**2
    optical = rates - natural
    if np.any(optical < 0):
        raise ValueError("Negative optical loss rate after natural-decay subtraction")
    covariance = np.diag(errors**2) + natural_error**2 * np.ones((6, 6))
    return dict(state_weights=STATE_WEIGHTS.tolist(),
        measured_bright_rates_s_inv=rates.tolist(), measured_rate_errors_s_inv=errors.tolist(),
        natural_decay_rate_s_inv=natural, natural_decay_rate_error_s_inv=natural_error,
        optical_bright_rates_s_inv=optical.tolist(),
        optical_bright_covariance_s_inv_squared=covariance.tolist(),
        mean_optical_bright_rate_s_inv=float(STATE_WEIGHTS @ optical),
        mean_optical_bright_rate_error_s_inv=float(np.sqrt(STATE_WEIGHTS @ covariance @ STATE_WEIGHTS)))


def equivalent_exposure(total_areas_rad, calibration_pi_times_s) -> float:
    """Time at the calibration's simultaneous two-beam intensity sum.

    chi_b = pi/(2*t_pi,b) is proportional to that beam's intensity at fixed
    optical detuning/polarization. Areas already integrate both gate loops.
    """
    areas, times = np.asarray(total_areas_rad, float), np.asarray(calibration_pi_times_s, float)
    if (areas.shape != (2,) or times.shape != (2,) or
            not np.all(np.isfinite([areas, times])) or np.any(areas < 0) or np.any(times <= 0)):
        raise ValueError("Require two nonnegative areas and two positive pi times")
    return float(np.sum(areas) / np.sum(np.pi / (2 * times)))


def scattering_hazards(exposure_s, rate_s_inv, rate_error_s_inv) -> dict:
    """First-order two-ion event counts; D5/2 returns bound the infidelity.

    Keep the measured bright branching fraction exactly. Use its complement for
    D5/2 to close the rounded published fractions to unity. The quoted D5/2
    branching uncertainty is shared by the total and return.
    """
    if any(not np.isfinite(x) or x < 0 for x in (exposure_s, rate_s_inv, rate_error_s_inv)):
        raise ValueError("Exposure and rates must be finite and nonnegative")
    loss = 2 * exposure_s * rate_s_inv
    error = 2 * exposure_s * rate_error_s_inv
    b = BRANCHING_RATIO_DETECTED
    ratio = (1 - b) / b
    return dict(loss=loss, loss_uncertainty=error,
        s12=loss * BRANCHING_RATIO_S12 / b, d32=loss * BRANCHING_RATIO_D32 / b,
        total=loss / b,
        total_uncertainty=float(np.hypot(error / b, loss * BRANCHING_D52_ERROR / b**2)),
        d52_return_bound=loss * ratio,
        d52_return_bound_uncertainty=float(np.hypot(error * ratio, loss * BRANCHING_D52_ERROR / b**2)))


def scattering_calibration(figure_id=FIGURE_ID) -> dict:
    """Beam pi times and mean natural-decay-subtracted bright-loss rate of the bright-loss scans."""
    fits = analyze_raman_scattering(rid=BESPOKE_RIDS).to_dict()
    if fits["spin_echo_factor"] != 1 or fits["fit_model"] != "exponential":
        raise ValueError("Require simultaneous-beam, single-pulse exponential scattering fits")
    pi_times = []
    for rid in BESPOKE_RIDS:
        run = load_experiment(rid, figure_id=figure_id)
        with h5py.File(run.file_path, "r") as archive:
            pi_times.append([float(archive["archive"][f"lines.raman{b}.pi_time"][()]) for b in (0, 1)])
    if (not np.allclose(pi_times, np.tile(pi_times[0], (6, 1)), rtol=1e-12, atol=0) or
            not np.allclose(np.array(pi_times[0]) * 1e6,
                [fits["pi_time_1_us"], fits["pi_time_2_us"]], rtol=1e-12, atol=0)):
        raise ValueError("Scattering fits and archives have inconsistent beam pi times")
    states = [fits["states"][f"{i}.0"] for i in range(6)]
    if [s["rid"] for s in states] != list(BESPOKE_RIDS):
        raise ValueError("Scattering-state ordering changed")
    tau, tau_err = d52_lifetime(figure_id)
    rates = average_optical_loss_rate([s["gamma_s_s_inv"] for s in states],
        [s["gamma_s_s_inv_err"] for s in states], tau, tau_err)
    return dict(source_rids=list(BESPOKE_RIDS), pi_times_s=pi_times[0],
                simultaneous_beam_rate=True, pulse_count=1, number_of_calibration_ions=1, **rates)


def branching() -> dict:
    return dict(s12=BRANCHING_RATIO_S12, d32=BRANCHING_RATIO_D32,
        detected=BRANCHING_RATIO_DETECTED, d52=1-BRANCHING_RATIO_DETECTED,
        d52_published=BRANCHING_RATIO_D52, d52_uncertainty=BRANCHING_D52_ERROR,
        reference=BRANCHING_REFERENCE)


def scattering_case(areas: dict, calibration: dict) -> dict:
    """Gate case: beam areas with their equivalent exposure and first-order two-ion event counts."""
    exposure = equivalent_exposure(areas["total_areas_rad"], calibration["pi_times_s"])
    return dict(**areas, equivalent_exposure_s=exposure,
        first_order_event_counts=scattering_hazards(exposure, calibration["mean_optical_bright_rate_s_inv"],
                                                    calibration["mean_optical_bright_rate_error_s_inv"]))
