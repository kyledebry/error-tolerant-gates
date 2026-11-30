"""Finite temperature of the driven COM mode in a closed spin-cat Bell gate.

Use the occupation-dependent, adiabatic effective coupling of Sorensen and
Molmer, PRA 62, 022311 (2000), Eq. (17), generalized from qubits to total Jz.
This is a closed-gate phase model, not a propagation of the applied waveform.
The n=0 phase is calibrated away; vacuum nonlinear dynamics stay in the
separate beyond-Lamb-Dicke panel. Heating and spectator modes are excluded.
"""

from functools import lru_cache

import numpy as np
from scipy.special import eval_genlaguerre

from config.motional import lamb_dicke_parameter
from src.analysis.error_channels.spectator_modes import closed_gate_errors, thermal_distribution


@lru_cache(maxsize=256)
def driven_mode_coupling(eta_squared: float, n_max: int) -> np.ndarray:
    """Effective phase relative to n=0, with all orders in eta in the sidebands.

    F_n = L_n^1(x)^2/(n+1) - L_(n-1)^1(x)^2/n, with the lower term zero
    at n=0. The common exp(-x) is absorbed into the vacuum calibration.
    In the LD limit F_n = 1 - 2*n*x + O(x^2).
    """
    if not np.isfinite(eta_squared) or eta_squared < 0 or n_max < 0:
        raise ValueError("Require nonnegative eta squared and occupation cutoff")
    n = np.arange(n_max + 1)
    upward = eval_genlaguerre(n, 1, eta_squared)**2 / (n + 1)
    result = upward - np.r_[0., upward[:-1]]
    result.setflags(write=False)
    return result


def driven_mode_temperature(nbar: float, *, eta_squared=None, phase_gain=None,
                            n_max=None) -> dict:
    """Thermal average at one common mean-phase calibration for all treatments.

    Curves vary nbar and calibrate the mean gate phase at each temperature.
    For an uncertainty excursion, pass the nominal phase_gain to keep the
    experimental calibration fixed. Detection pools before conditioning.
    """
    if not np.isfinite(nbar) or nbar < 0:
        raise ValueError("Require a nonnegative mean thermal occupation")
    eta_squared = lamb_dicke_parameter()**2 if eta_squared is None else float(eta_squared)
    if n_max is None:
        q = nbar / (1 + nbar)
        n_max = max(32, int(np.ceil(np.log(1e-32) / np.log(q)))) if q else 32
    weights, tail = thermal_distribution(nbar, n_max)
    coupling = driven_mode_coupling(eta_squared, n_max)
    mean = float(weights @ coupling)
    gain = 1 / mean if phase_gain is None else float(phase_gain)
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Require a positive mean-phase gain")
    # Subtract the mean before multiplying, retaining small phase differences.
    phases = .5 * np.pi * gain * (coupling - 1 / gain)
    metrics = closed_gate_errors(phases, weights, gate_mode="com")
    return dict(nbar=nbar, eta_squared=eta_squared, phase_gain=gain,
                n_max=n_max, thermal_tail_probability=tail,
                mean_phase_error_rad=float(weights @ phases), metrics=metrics)


def temperature_calibration() -> dict:
    """Isolate the thermal phase error at the SSB budget's measured COM occupation (SidebandThermometry
    ``ssb_motion.THERMOMETRY_RIDS['com']``)."""
    from src.analysis.error_channels.ssb_motion import THERMOMETRY_RIDS, sideband_thermometry
    fit = sideband_thermometry(THERMOMETRY_RIDS["com"])
    nominal = driven_mode_temperature(fit["nbar"])
    excursions = [driven_mode_temperature(max(0., nb), phase_gain=nominal["phase_gain"])
                  for nb in (fit["nbar"] - fit["error"], fit["nbar"] + fit["error"])]
    raw = nominal["metrics"]["raw"]
    values = [raw, *(r["metrics"]["raw"] for r in excursions)]
    return dict(source_rid=fit["rid"], nbar_uncertainty=fit["error"],
                nominal=nominal, uncertainty_excursions=excursions,
                estimate=(raw, min(values), max(values)))


def finite_temperature_metrics(nbar: float) -> dict:
    r = driven_mode_temperature(nbar)["metrics"]
    return dict(raw=r["raw"], corrected=r["error_corrected"],
                detected=r["error_detected"], rejected=r["rejection_probability"])


def small_temperature_scaling() -> dict:
    """Leading residual/raw ratios as nbar -> 0 at fixed experimental eta.

    A single initial phonon has probability nbar + O(nbar²). Its fixed error
    gives the linear terms; the mean-calibration shift on the vacuum starts
    at higher order. Use unflagged probability, since the mixture's total
    acceptance tends to one, not the one-phonon branch's conditional error.
    """
    coupling = driven_mode_coupling(lamb_dicke_parameter()**2, 1)
    phase = .5 * np.pi * (coupling[1] - coupling[0])
    one_phonon = closed_gate_errors(np.array([phase]), np.array([1.]))
    raw = one_phonon["raw"]
    return dict(raw_per_nbar=raw,
                corrected_per_p=one_phonon["error_corrected"] / raw,
                detected_per_p=one_phonon["unflagged_probability"] / raw)
