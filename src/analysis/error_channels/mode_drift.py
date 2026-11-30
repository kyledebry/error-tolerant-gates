"""Mode frequency drift analysis and logical Bell-state error propagation.

On 3 April 2026 the trap frequency was measured 15 times over ~31.6 minutes, each time with
three scans of successively finer resolution (+/-5000 Hz, +/-1000 Hz and +/-400 Hz).

The finest (+/-400 Hz) scan of each measurement is included and read here
(15 runs: RIDs 66604, 66607, 66610, 66613, 66616, 66619, 66622, 66625, 66628,
66631, 66634, 66637, 66640, 66643, 66646).

The measured frequency drift has standard deviation ~12.8 Hz and peak-to-peak
drift 43.7 Hz. This detuning drift is propagated through the echoed OxSmooth
Magnus trajectory to estimate logical Bell-state gate infidelity under raw,
ideal error-corrected, and error-detected scenarios.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.integrate import solve_ivp

from src.analysis.gate_sequence.simulation_timing import gate_timing
from src.analysis.error_channels.beam_path_displacement import displacement_channel_metrics
from src.data.loader import load_experiment
from src.simulation.spin_cat_code import spin_cat_bell_target

FIGURE_ID = "supplement.bell_state_budget_table"

# The finest (+/-400 Hz) scan of each of the 15 measurements on 2026-04-03
MODE_DRIFT_RIDS = [
    66604, 66607, 66610, 66613, 66616, 66619, 66622, 66625, 66628,
    66631, 66634, 66637, 66640, 66643, 66646,
]

# Start time of the 30-minute measurement series (its first, coarse scan, which is not included)
SERIES_T0_S = 1775219916.0307844


def build_oxsmooth_profiles(
    t_gate: float,
    frac_ramp: float = 0.05,
    delta_g_max: float = 9.0,
    delta_g_min: float = 1.2,
) -> Tuple[Any, Any]:
    """Amplitude and detuning profiles for OxSmooth pulse."""
    t_ramp = frac_ramp * t_gate
    amplitude_ramp = t_ramp-200e-9
    middle_duration = t_gate - 2.0 * t_ramp
    tau_d = middle_duration / 2.0
    j = 3
    b = 1.0 / (delta_g_max**j)
    c = (2.0 / tau_d) * (1.0 / (delta_g_min**j) - 1.0 / (delta_g_max**j))

    def amp(t: float) -> float:
        if t < amplitude_ramp:
            return float(np.sin(np.pi * t / (2.0 * amplitude_ramp)))
        elif t > (t_gate - amplitude_ramp):
            return float(np.sin(np.pi * (t_gate - t) / (2.0 * amplitude_ramp)))
        else:
            return 1.0

    def freq(t: float) -> float:
        if middle_duration <= 0 or t <= t_ramp or t >= (t_gate - t_ramp):
            return delta_g_max/(1-2*frac_ramp)
        t_mid = t - t_ramp
        t_eff = t_mid if t_mid <= tau_d else (middle_duration - t_mid)
        t_clamped = np.clip(t_eff, 0.0, tau_d)
        gterm = t_clamped / 2.0 - tau_d / (4.0 * np.pi) * np.sin(2.0 * np.pi * t_clamped / tau_d)
        return float((b + c * gterm) ** (-1.0 / j))/(1-2*frac_ramp)

    return amp, freq


def integrate_gate(
    phase_func: Any,
    force_scale: float = 1.0,
    t_pulse: float = 48.802e-6,
    t_echo: float = gate_timing()["force_gap_s"],
    single_loop: bool = False,
) -> Tuple[complex, float]:
    """Integrate echoed OxSmooth Magnus evolution in 1st order Lamb-Dicke.

    Returns:
        (alpha, theta) where alpha is residual displacement and theta is geometric phase.
    """
    amp, freq = build_oxsmooth_profiles(t_pulse)
    state = np.zeros(4)  # Re alpha, Im alpha, theta, psi

    for loop in ([1] if single_loop else [1, 2]):
        offset = (loop - 1) * (t_pulse + t_echo)
        sign = 1.0 if loop == 1 else -1.0
        state[3] = 0.0  # nominal beat phase psi resets between loops

        def rhs(local_time: float, u: np.ndarray) -> List[float]:
            elapsed = local_time * t_pulse
            phi_tot = -u[3] + phase_func(offset + elapsed)
            cis_val = np.cos(phi_tot) + 1j * np.sin(phi_tot)
            dalpha = -sign * force_scale * amp(elapsed) * cis_val
            return [
                float(dalpha.real),
                float(dalpha.imag),
                float(u[0] * dalpha.imag - u[1] * dalpha.real),
                float(2.0 * np.pi * freq(elapsed)),
            ]

        sol = solve_ivp(rhs, (0.0, 1.0), state, method="RK45", rtol=1e-10, atol=1e-12)
        state = sol.y[:, -1].copy()

    return complex(state[0], state[1]), float(state[2])


def calibrate_force(t_pulse: float = 48.802e-6) -> float:
    """Calibrate force scale to theta = -pi/4 per half (total -pi/2)."""
    _, theta_cal = integrate_gate(lambda t: 0.0, force_scale=1.0, t_pulse=t_pulse, single_loop=True)
    if theta_cal >= 0:
        raise ValueError("Unexpected geometric-phase orientation")
    return float(np.sqrt((-np.pi / 4.0) / theta_cal))


def simulate_detuning_errors(
    detuning_hz: float,
    t_pulse: float = 48.802e-6,
    t_echo: float = gate_timing()["force_gap_s"],
    force_scale: Optional[float] = None,
    target: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate raw, QEC, and detected infidelities for a static detuning offset."""
    if force_scale is None:
        force_scale = calibrate_force(t_pulse=t_pulse)
    if target is None:
        target = spin_cat_bell_target()

    phase_func = lambda t: 2.0 * np.pi * detuning_hz * t
    alpha, theta = integrate_gate(phase_func, force_scale=force_scale, t_pulse=t_pulse, t_echo=t_echo)
    metrics, _ = displacement_channel_metrics(alpha, theta, target)

    return {
        "detuning_hz": float(detuning_hz),
        "alpha_real": float(alpha.real),
        "alpha_imag": float(alpha.imag),
        "alpha_abs": float(abs(alpha)),
        "theta_rad": float(theta),
        "delta_theta_rad": float(theta + np.pi / 2.0),
        "raw_infidelity": float(metrics["state_infidelity"]),
        "error_corrected_infidelity": float(metrics["error_corrected_infidelity"]),
        "error_detected_infidelity": float(metrics["postselected_infidelity"]),
        "erasure_probability": float(metrics["erasure_probability"]),
    }


def load_mode_drift_data(
    rids: List[int] = MODE_DRIFT_RIDS,
    figure_id: Optional[str] = FIGURE_ID,
) -> Dict[str, Any]:
    """Import and parse the 15 fine-scan trap frequency runs from 2026-04-03."""
    runs_data = []
    times = []
    freqs = []
    errs = []

    for idx, rid in enumerate(rids):
        note = f"Fine-resolution (+/-400 Hz) motional frequency calibration, measurement {idx + 1}/15"
        run = load_experiment(rid, figure_id=figure_id, notes=note)
        with h5py.File(run.file_path, "r") as archive:
            st = float(archive["start_time"][()]) if "start_time" in archive else float(run.start_time or 0.0)
            f_meas = float(archive["datasets"]["volt.frequency_measured"][()])
            f_err = float(archive["datasets"]["volt.frequency_measured_err"][()])

        dt_s = st - SERIES_T0_S
        dt_h = dt_s / 3600.0

        times.append(st)
        freqs.append(f_meas)
        errs.append(f_err)

        runs_data.append({
            "rid": int(rid),
            "triple_index": idx + 1,
            "start_time_s": st,
            "elapsed_time_s": dt_s,
            "elapsed_time_hours": dt_h,
            "frequency_hz": f_meas,
            "frequency_err_hz": f_err,
        })

    freqs_arr = np.array(freqs, dtype=float)
    errs_arr = np.array(errs, dtype=float)
    times_arr = np.array(times, dtype=float)
    dt_h_arr = (times_arr - SERIES_T0_S) / 3600.0

    n_runs = len(rids)
    mean_f = float(np.mean(freqs_arr))
    std_f = float(np.std(freqs_arr, ddof=1))
    std_err_f = float(std_f / np.sqrt(2 * (n_runs - 1)))
    min_f = float(np.min(freqs_arr))
    max_f = float(np.max(freqs_arr))
    peak_to_peak = max_f - min_f

    slope_per_s, intercept = np.polyfit(times_arr - times_arr[0], freqs_arr, 1)
    slope_per_h, intercept_h = np.polyfit(dt_h_arr, freqs_arr, 1)

    diffs = np.diff(freqs_arr)
    rms_diff = float(np.sqrt(np.mean(diffs**2)))

    stats = {
        "n_measurements": n_runs,
        "series_t0_s": SERIES_T0_S,
        "mean_frequency_hz": mean_f,
        "std_frequency_hz": std_f,
        "std_err_frequency_hz": std_err_f,
        "min_frequency_hz": min_f,
        "max_frequency_hz": max_f,
        "peak_to_peak_hz": peak_to_peak,
        "linear_drift_slope_hz_per_h": float(slope_per_h),
        "linear_drift_slope_hz_per_s": float(slope_per_s),
        "linear_drift_intercept_hz": float(intercept_h),
        "consecutive_rms_diff_hz": rms_diff,
        "mean_measurement_err_hz": float(np.mean(errs_arr)),
    }

    return {
        "runs": runs_data,
        "statistics": stats,
    }
