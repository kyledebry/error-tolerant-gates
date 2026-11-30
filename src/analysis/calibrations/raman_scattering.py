"""Raman scattering rate analysis for multi-level D_5/2 states.

Analyzes experimental gate duration / pulse time scans (RamanScattering runs RIDs 108363, 108366-108370)
measuring off-resonant Raman scattering errors that decay from D_5/2 into the bright
S_1/2 manifold. Fits the spontaneous scattering rate for different m_J and |m_J| states,
accounts for the branching ratio of P_3/2 into S_1/2 (93%), and compares against
theoretical predictions derived from the individual Raman beam pi times and laser detuning.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.optimize import curve_fit

from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

# Physical constants and Ca-40 atomic parameters
P32_LIFETIME_S: float = 7.1e-9  # Lifetime of 4p 2P_3/2 state in 40Ca+ (~7.1 ns)
# Precision branching fractions from 4p 2P_3/2 in 40Ca+:
# Gerritsma et al., Eur. Phys. J. D 50, 13 (2008), arXiv:0807.2905.
#   P_3/2 -> 4s 2S_1/2:  0.9347(3)
#   P_3/2 -> 3d 2D_5/2:  0.0587(2)
#   P_3/2 -> 3d 2D_3/2:  0.00661(4)
BRANCHING_RATIO_S12: float = 0.9347
BRANCHING_RATIO_D32: float = 0.00661
BRANCHING_RATIO_D52: float = 0.0587  # P3/2 -> D5/2 branching fraction, 0.0587(2): R. Gerritsma et al., "Precision measurement of the branching fractions of the 4p 2P3/2 decay of Ca II", Eur. Phys. J. D 50, 13-19 (2008)
# Total detected branching ratio during 397 nm Doppler readout:
# Decays to S_1/2 are directly bright; decays to D_3/2 are repumped by 866 nm
# into S_1/2 and are also detected as bright. Decays to D_5/2 remain in the dark shelf.
BRANCHING_RATIO_DETECTED: float = BRANCHING_RATIO_S12 + BRANCHING_RATIO_D32  # 0.94131 (94.13%)
DETUNING_FILE = Path(__file__).resolve().parents[3] / "data/inputs/raman_detuning.json"
SPEED_OF_LIGHT_M_S: float = 299792458.0


def raman_detuning_hz(setting: str) -> float:
    """Raman laser detuning from the 854 nm line (Hz; negative: red) from the wavemeter readings in
    data/inputs/raman_detuning.json. ``setting``: ``"benchmarking"`` (frequencies) or ``"bell_state"``
    (wavelengths)."""
    reading = json.loads(DETUNING_FILE.read_text())[setting]
    if "laser_thz" in reading:
        return (reading["laser_thz"] - reading["line_thz"]) * 1e12
    return SPEED_OF_LIGHT_M_S * (1 / (reading["laser_wavelength_nm"] * 1e-9) - 1 / (reading["line_wavelength_nm"] * 1e-9))


DEFAULT_RAMAN_DETUNING_HZ: float = raman_detuning_hz("bell_state")  # about -1.776 THz
BESPOKE_RIDS: Tuple[int, ...] = (108363, 108367, 108366, 108368, 108369, 108370)

# Mapping of state index (0..5) to (m_J, |m_J|, label)
STATE_MAP: Dict[float, Tuple[float, float, str]] = {
    0.0: (-2.5, 2.5, "m_J = -5/2"),
    1.0: (-1.5, 1.5, "m_J = -3/2"),
    2.0: (-0.5, 0.5, "m_J = -1/2"),
    3.0: (0.5, 0.5, "m_J = +1/2"),
    4.0: (1.5, 1.5, "m_J = +3/2"),
    5.0: (2.5, 2.5, "m_J = +5/2"),
}


@dataclass
class SingleStateScatteringResult:
    """Decay and Raman scattering rate fit results for a single m_J sublevel."""

    prep_transition: float
    m_j: float
    abs_m_j: float
    state_label: str
    t_durations: np.ndarray
    p_avg: np.ndarray
    p_avg_err: np.ndarray

    # Primary fit results (exponential by default, or linear)
    y0: float
    y0_err: float
    gamma_s: float  # Measured decay rate into detected bright states (S_1/2 + D_3/2) (s^-1)
    gamma_s_err: float
    chi2: float
    dof: int
    reduced_chi2: float

    gamma_scat: float  # Total Raman scattering rate (s^-1)
    gamma_scat_err: float

    # Theoretical prediction
    predicted_gamma_scat: float
    predicted_gamma_s: float

    # Precision branching fractions from P_3/2 level in 40Ca+:
    #   P_3/2 -> 4s 2S_1/2: 0.9347 (93.47%)
    #   P_3/2 -> 3d 2D_3/2: 0.00661 (0.66%)
    #   Combined detected branching (S_1/2 + D_3/2): 0.94131 (94.13%)
    # Gamma_scat = Gamma_decay / branching_ratio_detected
    branching_ratio_s12: float = BRANCHING_RATIO_S12
    branching_ratio_d32: float = BRANCHING_RATIO_D32
    branching_ratio_detected: float = BRANCHING_RATIO_DETECTED

    # Linear model results: y(t) = y0 + Gamma_S * t
    y0_lin: float = 0.0
    y0_lin_err: float = 0.0
    gamma_s_lin: float = 0.0
    gamma_s_lin_err: float = 0.0
    gamma_scat_lin: float = 0.0
    gamma_scat_lin_err: float = 0.0
    chi2_lin: float = 0.0
    reduced_chi2_lin: float = 0.0

    # Exponential model results: y(t) = 1 - (1 - y0) * exp(-Gamma_S * t)
    gamma_s_exp: float = 0.0
    gamma_s_exp_err: float = 0.0
    gamma_scat_exp: float = 0.0
    gamma_scat_exp_err: float = 0.0
    y0_exp: float = 0.0
    y0_exp_err: float = 0.0
    chi2_exp: float = 0.0
    reduced_chi2_exp: float = 0.0

    fit_model: str = "exponential"
    rid: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prep_transition": self.prep_transition,
            "m_j": self.m_j,
            "abs_m_j": self.abs_m_j,
            "state_label": self.state_label,
            "rid": self.rid,
            "y0": self.y0,
            "y0_err": self.y0_err,
            "gamma_s_s_inv": self.gamma_s,
            "gamma_s_s_inv_err": self.gamma_s_err,
            "gamma_scat_s_inv": self.gamma_scat,
            "gamma_scat_s_inv_err": self.gamma_scat_err,
            "predicted_gamma_scat_s_inv": self.predicted_gamma_scat,
            "predicted_gamma_s_s_inv": self.predicted_gamma_s,
            "branching_ratio_s12": self.branching_ratio_s12,
            "branching_ratio_d32": self.branching_ratio_d32,
            "branching_ratio_detected": self.branching_ratio_detected,
            "chi2": self.chi2,
            "dof": self.dof,
            "reduced_chi2": self.reduced_chi2,
            "fit_model": self.fit_model,
            "gamma_s_lin": self.gamma_s_lin,
            "gamma_s_lin_err": self.gamma_s_lin_err,
            "gamma_scat_lin": self.gamma_scat_lin,
            "gamma_scat_lin_err": self.gamma_scat_lin_err,
            "y0_lin": self.y0_lin,
            "y0_lin_err": self.y0_lin_err,
            "chi2_lin": self.chi2_lin,
            "reduced_chi2_lin": self.reduced_chi2_lin,
            "gamma_s_exp": self.gamma_s_exp,
            "gamma_s_exp_err": self.gamma_s_exp_err,
            "gamma_scat_exp": self.gamma_scat_exp,
            "gamma_scat_exp_err": self.gamma_scat_exp_err,
            "y0_exp": self.y0_exp,
            "y0_exp_err": self.y0_exp_err,
            "chi2_exp": self.chi2_exp,
            "reduced_chi2_exp": self.reduced_chi2_exp,
        }


@dataclass
class RamanScatteringAnalysisResult:
    """Complete Raman scattering analysis results across all measured m_J states."""

    rid: int
    detuning_hz: float
    detuning_thz: float
    pi_time_s: float
    two_pi_time_s: float
    chi_rad_s: float
    rids: List[int] = field(default_factory=list)
    branching_ratio_s12: float = BRANCHING_RATIO_S12
    branching_ratio_d32: float = BRANCHING_RATIO_D32
    branching_ratio_detected: float = BRANCHING_RATIO_DETECTED
    p32_lifetime_s: float = P32_LIFETIME_S
    states: Dict[float, SingleStateScatteringResult] = field(default_factory=dict)
    pi_times_s: Optional[Tuple[float, float]] = None
    pi_time_1_us: Optional[float] = None
    pi_time_2_us: Optional[float] = None
    spin_echo_factor: float = 1.0
    fit_model: str = "exponential"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rid": self.rid,
            "rids": self.rids,
            "detuning_hz": self.detuning_hz,
            "detuning_thz": self.detuning_thz,
            "pi_time_us": self.pi_time_s * 1e6,
            "two_pi_time_us": self.two_pi_time_s * 1e6,
            "pi_time_1_us": self.pi_time_1_us,
            "pi_time_2_us": self.pi_time_2_us,
            "chi_rad_s": self.chi_rad_s,
            "branching_ratio_s12": self.branching_ratio_s12,
            "branching_ratio_d32": self.branching_ratio_d32,
            "branching_ratio_detected": self.branching_ratio_detected,
            "p32_lifetime_ns": self.p32_lifetime_s * 1e9,
            "spin_echo_factor": self.spin_echo_factor,
            "fit_model": self.fit_model,
            "states": {str(k): v.to_dict() for k, v in self.states.items()},
        }


def compute_theoretical_scattering_rate(
    m_j: float,
    two_pi_time_s: float,
    detuning_hz: float = DEFAULT_RAMAN_DETUNING_HZ,
    p32_lifetime_s: float = P32_LIFETIME_S,
    branching_ratio_detected: float = BRANCHING_RATIO_DETECTED,
) -> Tuple[float, float]:
    """Compute theoretical total Raman scattering rate and detected decay rate to (S_1/2 + D_3/2).

    The J_z^2 interaction coefficient chi is determined by the 2pi revival time. For an ion prepared in |<-5/2_X>|, the population
    returns to 1 at t_{2pi} = 2 * t_{pi} = pi / chi, giving chi_i = pi / (2 * t_{pi, i}).

    When both Raman beams are on simultaneously, spontaneous photon scattering is an
    incoherent process whose total rate is the sum of rates from both beams:
        chi_tot = chi_1 + chi_2 = (pi / 2) * (1 / t1 + 1 / t2).

    The ac Stark shift (including scalar and tensor components) on sublevel m_J is:
        delta_omega(m_J) = chi_tot * (15/4 + m_J^2).
    For |m_J| = 5/2, 3/2, 1/2, the quadratic factor (15/4 + m_J^2) evaluates to 10, 6, 4.

    The total Raman scattering rate in second-order perturbation theory (Kramers-Heisenberg):
        Gamma_scat(m_J) = (Gamma_{P_3/2} / (2 * pi * |Delta|)) * delta_omega(m_J).
    The detected decay rate to the S_1/2 and D_3/2 manifolds (both bright under 866 nm readout) is:
        Gamma_det(m_J) = b_det * Gamma_scat(m_J), where b_det = b_S + b_D3/2 = 0.9413.

    Returns:
        (gamma_scat, gamma_s) in s^-1.
    """
    b_det = branching_ratio_detected
    gamma_p32 = 1.0 / p32_lifetime_s
    delta_rad = 2.0 * np.pi * abs(detuning_hz)

    chi = np.pi / two_pi_time_s

    quadratic_factor = 15.0 / 4.0 + m_j**2
    delta_omega = chi * quadratic_factor
    gamma_scat = (gamma_p32 / delta_rad) * delta_omega
    gamma_s = b_det * gamma_scat
    return float(gamma_scat), float(gamma_s)


def analyze_raman_scattering(
    rid: Tuple[int, ...] = BESPOKE_RIDS,
    detuning_hz: float = DEFAULT_RAMAN_DETUNING_HZ,
    branching_ratio_detected: float = BRANCHING_RATIO_DETECTED,
    p32_lifetime_s: float = P32_LIFETIME_S,
) -> RamanScatteringAnalysisResult:
    """Analyze Raman scattering data from the bespoke experiment RIDs, with an exponential fit per state.

    Args:
        rid: Sequence of ARTIQ Run IDs (default: BESPOKE_RIDS).
        detuning_hz: Raman laser detuning from 854 nm (default: the Bell-state setting, about -1.776 THz).
        branching_ratio_detected: Detected decay branching fraction into (S_1/2 + D_3/2) (default 0.9413).
        p32_lifetime_s: Radiative lifetime of 4p 2P_3/2 (default 7.1 ns).

    The Raman beam pi times are read from the archive of the first run. Pulse durations are multiplied by 2
    for LogicalQubitGate experiments (spin echo arms) and by 1 otherwise.

    Returns:
        RamanScatteringAnalysisResult containing fits, derived scattering rates,
        and theoretical comparisons.
    """
    target_rids = tuple(rid)
    single_rid = int(target_rids[0])
    all_rids = [int(r) for r in target_rids]

    b_det = branching_ratio_detected

    runs_to_process: List[NDScanRun] = []
    for r in target_rids:
        runs_to_process.append(load_experiment(r, figure_id="supplement.bell_state_budget_table"))

    # Raman beam pi times from the first run's HDF5 archive
    with h5py.File(runs_to_process[0].file_path, "r") as hf:
        t2 = float(hf["archive"]["lines.raman1.pi_time"][()])
        t1 = float(hf["archive"]["lines.raman0.pi_time"][()])
    # Two Raman beams: each beam has chi_i = pi / (2 * t_i).
    # Incoherent photon scattering adds rates: Gamma_tot = Gamma_1 + Gamma_2 proportional to chi_tot = chi_1 + chi_2.
    chi_1 = np.pi / (2.0 * t1)
    chi_2 = np.pi / (2.0 * t2)
    chi = chi_1 + chi_2
    two_pi_time_s = np.pi / chi
    eff_pi_time_s = two_pi_time_s / 2.0
    pi_time_1_us = t1 * 1e6
    pi_time_2_us = t2 * 1e6
    pi_times_tuple = (t1, t2)

    # Collect data per state index (0.0 .. 5.0) across all provided runs
    state_data: Dict[float, Dict[str, np.ndarray]] = {}

    for cur_run in runs_to_process:
        cur_rid = int(getattr(cur_run, "rid", single_rid))
        # Determine whether this run is LogicalQubitGate
        is_logical_qubit_gate = "LogicalQubitGate" in str(getattr(cur_run, "class_name", "")) or any(
            "logical_qubit_gate" in k for k in cur_run.axes
        )
        cur_spin_echo_factor = 2.0 if is_logical_qubit_gate else 1.0

        # Look for prep / state: either as an axis or in params
        run_prep_axis = None
        for k in [
            "readout_erasures.ErasureSPAM.qubit_state",
            "ndscan_smooth_gate.SmoothGate.prep_transition",
        ]:
            if k in cur_run.axes:
                run_prep_axis = np.array(cur_run.axes[k])
                break

        if run_prep_axis is None and "axis_1" in cur_run.axes:
            cand = np.array(cur_run.axes["axis_1"])
            # Check if axis_1 is discrete states 0..5
            if np.all(np.isin(cand, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])):
                run_prep_axis = cand

        # Duration axis
        run_dur_axis = None
        for k in [
            "raman_scattering.RamanScattering.raman_time",
            "logical_qubit_gate.LogicalQubitGate.pulse_time",
            "ndscan_smooth_gate.SmoothGate.gate_duration",
            "axis_0",
            "axis_1",
        ]:
            if k in cur_run.axes:
                cand = np.array(cur_run.axes[k])
                if cand is not run_prep_axis:
                    run_dur_axis = cand * cur_spin_echo_factor
                    break
        if run_dur_axis is None:
            run_dur_axis = np.array(cur_run.axes.get("axis_0", [0.0])) * cur_spin_echo_factor

        p_vals = np.array(cur_run.channels.get("P_avg", []))
        p_err_vals = np.array(cur_run.channel_errors.get("P_avg", []))

        if run_prep_axis is not None:
            # Multi-state scan in single run
            for pt in STATE_MAP.keys():
                mask = np.isclose(run_prep_axis, pt)
                if np.any(mask):
                    state_data[pt] = {
                        "t": run_dur_axis[mask],
                        "p": p_vals[mask],
                        "perr": p_err_vals[mask],
                        "spin_echo_factor": cur_spin_echo_factor,
                        "rid": cur_rid,
                    }
        else:
            # Single state run: state from params
            st_param = None
            for p_key in [
                "raman_scattering.RamanScattering.qubit_state",
                "qubit_state",
            ]:
                if p_key in getattr(cur_run, "params", {}):
                    st_param = float(cur_run.params[p_key])
                    break
            if st_param is not None and st_param in STATE_MAP:
                state_data[st_param] = {
                    "t": run_dur_axis,
                    "p": p_vals,
                    "perr": p_err_vals,
                    "spin_echo_factor": cur_spin_echo_factor,
                    "rid": cur_rid,
                }

    state_results = {}
    effective_spin_echo_factor: float = 1.0

    for pt, (m_val, abs_m_val, label) in STATE_MAP.items():
        if pt not in state_data:
            continue

        st_info = state_data[pt]
        effective_spin_echo_factor = float(st_info.get("spin_echo_factor", 1.0))
        t_data = np.asarray(st_info["t"], dtype=float)
        sort_idx = np.argsort(t_data)
        t_sorted = t_data[sort_idx]

        p_data = np.asarray(st_info["p"], dtype=float)[sort_idx]
        p_err = np.asarray(st_info["perr"], dtype=float)[sort_idx]

        # Clamp zeros or NaNs in errors
        p_err = np.where(np.isnan(p_err) | (p_err <= 0), np.median(p_err[p_err > 0]) if np.any(p_err > 0) else 0.05, p_err)

        # 1. Linear fit: y(t) = y0 + Gamma_S * t
        def lin_model(t, y0, g):
            return y0 + g * t

        popt_lin, pcov_lin = curve_fit(
            lin_model,
            t_sorted,
            p_data,
            p0=[p_data[0], (p_data[-1] - p_data[0]) / max(1e-6, t_sorted[-1])],
            sigma=p_err,
            absolute_sigma=True,
        )
        perr_lin = np.sqrt(np.diag(pcov_lin))

        y0_lin, gamma_s_lin = float(popt_lin[0]), float(popt_lin[1])
        y0_lin_err, gamma_s_lin_err = float(perr_lin[0]), float(perr_lin[1])

        residuals_lin = p_data - lin_model(t_sorted, y0_lin, gamma_s_lin)
        chi2_lin = float(np.sum((residuals_lin / p_err) ** 2))
        dof = len(t_sorted) - 2
        red_chi2_lin = chi2_lin / dof if dof > 0 else 0.0

        gamma_scat_lin = gamma_s_lin / b_det
        gamma_scat_lin_err = gamma_s_lin_err / b_det

        # 2. Exponential fit: y(t) = 1 - (1 - y0) * exp(-Gamma_S * t)
        def exp_model(t, y0_e, g_e):
            return 1.0 - (1.0 - y0_e) * np.exp(-g_e * t)

        try:
            popt_exp, pcov_exp = curve_fit(
                exp_model,
                t_sorted,
                p_data,
                p0=[p_data[0], max(1.0, gamma_s_lin)],
                bounds=([0.0, 0.0], [0.5, 2000.0]),
                sigma=p_err,
                absolute_sigma=True,
            )
            perr_exp = np.sqrt(np.diag(pcov_exp))
            y0_exp, gamma_s_exp = float(popt_exp[0]), float(popt_exp[1])
            y0_exp_err, gamma_s_exp_err = float(perr_exp[0]), float(perr_exp[1])
            res_exp = p_data - exp_model(t_sorted, y0_exp, gamma_s_exp)
            chi2_exp = float(np.sum((res_exp / p_err) ** 2))
            red_chi2_exp = chi2_exp / dof if dof > 0 else 0.0
        except Exception:
            y0_exp, gamma_s_exp = y0_lin, gamma_s_lin
            y0_exp_err, gamma_s_exp_err = y0_lin_err, gamma_s_lin_err
            chi2_exp, red_chi2_exp = chi2_lin, red_chi2_lin

        gamma_scat_exp = gamma_s_exp / b_det
        gamma_scat_exp_err = gamma_s_exp_err / b_det

        # Primary rates: exponential fit
        y0_prim, y0_prim_err = y0_exp, y0_exp_err
        gamma_s_prim, gamma_s_prim_err = gamma_s_exp, gamma_s_exp_err
        gamma_scat_prim, gamma_scat_prim_err = gamma_scat_exp, gamma_scat_exp_err
        chi2_prim, red_chi2_prim = chi2_exp, red_chi2_exp

        # Theoretical prediction
        th_scat, th_s = compute_theoretical_scattering_rate(
            m_val,
            two_pi_time_s=two_pi_time_s,
            detuning_hz=detuning_hz,
            p32_lifetime_s=p32_lifetime_s,
            branching_ratio_detected=b_det,
        )

        state_results[pt] = SingleStateScatteringResult(
            prep_transition=pt,
            m_j=m_val,
            abs_m_j=abs_m_val,
            state_label=label,
            t_durations=t_sorted,
            p_avg=p_data,
            p_avg_err=p_err,
            rid=int(st_info.get("rid", single_rid)),
            y0=y0_prim,
            y0_err=y0_prim_err,
            gamma_s=gamma_s_prim,
            gamma_s_err=gamma_s_prim_err,
            chi2=chi2_prim,
            dof=dof,
            reduced_chi2=red_chi2_prim,
            branching_ratio_s12=BRANCHING_RATIO_S12,
            branching_ratio_d32=BRANCHING_RATIO_D32,
            branching_ratio_detected=b_det,
            gamma_scat=gamma_scat_prim,
            gamma_scat_err=gamma_scat_prim_err,
            predicted_gamma_scat=th_scat,
            predicted_gamma_s=th_s,
            y0_lin=y0_lin,
            y0_lin_err=y0_lin_err,
            gamma_s_lin=gamma_s_lin,
            gamma_s_lin_err=gamma_s_lin_err,
            gamma_scat_lin=gamma_scat_lin,
            gamma_scat_lin_err=gamma_scat_lin_err,
            chi2_lin=chi2_lin,
            reduced_chi2_lin=red_chi2_lin,
            gamma_s_exp=gamma_s_exp,
            gamma_s_exp_err=gamma_s_exp_err,
            gamma_scat_exp=gamma_scat_exp,
            gamma_scat_exp_err=gamma_scat_exp_err,
            y0_exp=y0_exp,
            y0_exp_err=y0_exp_err,
            chi2_exp=chi2_exp,
            reduced_chi2_exp=red_chi2_exp,
            fit_model="exponential",
        )

    return RamanScatteringAnalysisResult(
        rid=single_rid,
        rids=all_rids,
        detuning_hz=detuning_hz,
        detuning_thz=detuning_hz / 1e12,
        pi_time_s=eff_pi_time_s,
        two_pi_time_s=two_pi_time_s,
        chi_rad_s=float(chi),
        branching_ratio_s12=BRANCHING_RATIO_S12,
        branching_ratio_d32=BRANCHING_RATIO_D32,
        branching_ratio_detected=b_det,
        p32_lifetime_s=p32_lifetime_s,
        states=state_results,
        pi_times_s=pi_times_tuple,
        pi_time_1_us=pi_time_1_us,
        pi_time_2_us=pi_time_2_us,
        spin_echo_factor=effective_spin_echo_factor,
        fit_model="exponential",
    )
