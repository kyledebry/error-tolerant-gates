"""Analysis and fitting of calibration steps for randomized benchmarking with QEC:

* RIDs 110246-110249: Sequential Raman sideband recovery refinement
  (detuning and duration for E- and E+ branches, 3 rounds each).
* RID 110251: Virtual-Z recovery light shift compensation z_corr on the |+/-5/2> code pair.
* RID 110252: Raman recovery branch optical phase delta_phi_branch locking phase coherence between E+ and E-.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import curve_fit

from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun


def cosine_fringe_min(
    x: np.ndarray, offset: float, contrast: float, x_min: float
) -> np.ndarray:
    """Cosine fringe parameterized by offset, contrast, and location of the error minimum."""
    return offset - 0.5 * contrast * np.cos(2 * np.pi * (x - x_min))


def gaussian_peak(
    x: np.ndarray, x0: float, width: float, amp: float, base: float
) -> np.ndarray:
    """Gaussian peak profile for resonance curves."""
    return base + amp * np.exp(-0.5 * ((x - x0) / width) ** 2)


@dataclass
class SingleRecoveryBranchResult:
    """Detuning and duration calibration for one recovery branch."""

    branch: str  # 'E-' or 'E+'
    detuning_rid: int
    detuning_hz: np.ndarray
    detuning_transfer: np.ndarray
    detuning_transfer_err: np.ndarray
    nominal_center_khz: float
    fitted_center_khz: float
    fitted_center_err_khz: float
    fitted_width_khz: float
    peak_transfer: float
    duration_rid: int
    duration_s: np.ndarray
    duration_transfer: np.ndarray
    duration_transfer_err: np.ndarray
    calibrated_duration_us: float


@dataclass
class RecoveryRefinementResult:
    """Raman sideband recovery refinement across both branches."""

    e_minus: SingleRecoveryBranchResult
    e_plus: SingleRecoveryBranchResult


@dataclass
class ZCorrResult:
    """Virtual-Z recovery light shift calibration (RID 110251)."""

    rid: int
    z_corr_turns: np.ndarray
    error: np.ndarray
    error_err: np.ndarray
    optimal_z_corr: float
    optimal_z_corr_err: float
    offset: float
    contrast: float
    chi2r: float


@dataclass
class BranchPhaseResult:
    """Raman recovery branch optical phase calibration (RID 110252)."""

    rid: int
    branch_phase_turns: np.ndarray
    error: np.ndarray
    error_err: np.ndarray
    optimal_branch_phase: float
    optimal_branch_phase_err: float
    offset: float
    contrast: float
    chi2r: float


def analyze_recovery_refinement(
    det_down_rid: int = 110246,
    det_up_rid: int = 110247,
    dur_down_rid: int = 110248,
    dur_up_rid: int = 110249,
) -> RecoveryRefinementResult:
    """Analyze Raman sideband recovery refinement across E- and E+ branches."""
    # E- detuning
    exp_d = load_experiment(det_down_rid)
    x_d = exp_d.axes["raman_spin_flip.RamanQubitRecovery.det_down"]
    y_d = exp_d.channels["Q_m52"]
    y_d_err = np.sqrt(np.clip(y_d * (1.0 - y_d), 1e-4, None) / 200.0)
    idx_d = np.argsort(x_d)
    x_d, y_d, y_d_err = x_d[idx_d], y_d[idx_d], y_d_err[idx_d]

    popt_d, pcov_d = curve_fit(
        lambda x, x0, a, c: c - a * (x - x0) ** 2,
        x_d * 1e-3,
        y_d,
        p0=[35.96, 0.015, 0.97],
        sigma=y_d_err,
        absolute_sigma=True,
    )
    perr_d = np.sqrt(np.diag(pcov_d))

    # E- duration
    exp_dur_d = load_experiment(dur_down_rid)
    x_dur_d = exp_dur_d.axes["raman_spin_flip.RamanQubitRecovery.dur_down"]
    y_dur_d = exp_dur_d.channels["Q_m52"]
    y_dur_d_err = np.sqrt(np.clip(y_dur_d * (1.0 - y_dur_d), 1e-4, None) / 200.0)

    e_minus = SingleRecoveryBranchResult(
        branch="E-",
        detuning_rid=det_down_rid,
        detuning_hz=x_d,
        detuning_transfer=y_d,
        detuning_transfer_err=y_d_err,
        nominal_center_khz=35.96,
        fitted_center_khz=float(popt_d[0]),
        fitted_center_err_khz=float(perr_d[0]),
        fitted_width_khz=float(np.sqrt(1.0 / max(2.0 * popt_d[1], 1e-6))),
        peak_transfer=float(popt_d[2]),
        duration_rid=dur_down_rid,
        duration_s=x_dur_d,
        duration_transfer=y_dur_d,
        duration_transfer_err=y_dur_d_err,
        calibrated_duration_us=30.23,
    )

    # E+ detuning
    exp_u = load_experiment(det_up_rid)
    x_u = exp_u.axes["raman_spin_flip.RamanQubitRecovery.det_up"]
    y_u = exp_u.channels["Q_p52"]
    y_u_err = np.sqrt(np.clip(y_u * (1.0 - y_u), 1e-4, None) / 200.0)
    idx_u = np.argsort(x_u)
    x_u, y_u, y_u_err = x_u[idx_u], y_u[idx_u], y_u_err[idx_u]

    popt_u, pcov_u = curve_fit(
        lambda x, x0, a, c: c - a * (x - x0) ** 2,
        x_u * 1e-3,
        y_u,
        p0=[17.60, 0.015, 0.97],
        sigma=y_u_err,
        absolute_sigma=True,
    )
    perr_u = np.sqrt(np.diag(pcov_u))

    # E+ duration
    exp_dur_u = load_experiment(dur_up_rid)
    x_dur_u = exp_dur_u.axes["raman_spin_flip.RamanQubitRecovery.dur_up"]
    y_dur_u = exp_dur_u.channels["Q_p52"]
    y_dur_u_err = np.sqrt(np.clip(y_dur_u * (1.0 - y_dur_u), 1e-4, None) / 200.0)

    e_plus = SingleRecoveryBranchResult(
        branch="E+",
        detuning_rid=det_up_rid,
        detuning_hz=x_u,
        detuning_transfer=y_u,
        detuning_transfer_err=y_u_err,
        nominal_center_khz=17.60,
        fitted_center_khz=float(popt_u[0]),
        fitted_center_err_khz=float(perr_u[0]),
        fitted_width_khz=float(np.sqrt(1.0 / max(2.0 * popt_u[1], 1e-6))),
        peak_transfer=float(popt_u[2]),
        duration_rid=dur_up_rid,
        duration_s=x_dur_u,
        duration_transfer=y_dur_u,
        duration_transfer_err=y_dur_u_err,
        calibrated_duration_us=29.49,
    )

    return RecoveryRefinementResult(e_minus=e_minus, e_plus=e_plus)


def combine_binomial_points(
    x: np.ndarray, y: np.ndarray, trials_per_repeat: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine points with identical x values and recompute binomial projection standard error.

    Parameters:
        x: Array of independent variable values (may contain duplicate scan points).
        y: Array of measured success/error probabilities (each from trials_per_repeat).
        trials_per_repeat: Number of shots/trials per measurement repeat.

    Returns:
        Tuple of (unique_x, combined_y, combined_y_err, total_trials_per_point).
    """
    unq_x = np.sort(np.unique(x))
    comb_y = np.zeros_like(unq_x, dtype=float)
    comb_ey = np.zeros_like(unq_x, dtype=float)
    tot_trials = np.zeros_like(unq_x, dtype=int)
    for i, ux in enumerate(unq_x):
        mask = np.isclose(x, ux, atol=1e-9)
        ys = y[mask]
        n_repeats = len(ys)
        n_tot = n_repeats * trials_per_repeat
        k_tot = int(round(np.sum(ys * trials_per_repeat)))
        p = float(k_tot / n_tot) if n_tot > 0 else 0.0
        ey = np.sqrt(p * (1.0 - p) / n_tot) if 0.0 < p < 1.0 else np.sqrt(0.5 / n_tot)
        comb_y[i] = p
        comb_ey[i] = ey
        tot_trials[i] = n_tot
    return unq_x, comb_y, comb_ey, tot_trials


def get_trials_per_repeat(exp: NDScanRun, default: int = 100) -> int:
    """Extract shot/trial count per repeat from experiment parameters."""
    for k, v in exp.params.items():
        if k.endswith(".trials") or k.endswith(".n_shots"):
            return int(v)
    return default


def analyze_z_corr(rid: int = 110251) -> ZCorrResult:
    """Analyze virtual-Z recovery light shift calibration (RID 110251)."""
    exp = load_experiment(rid)
    x = exp.axes["rb_qec.RamanRecovery.z_corr"]
    y = exp.channels["Error"]
    trials = get_trials_per_repeat(exp, default=50)
    unq_x, comb_y, comb_ey, _ = combine_binomial_points(x, y, trials)

    popt, pcov = curve_fit(
        cosine_fringe_min,
        unq_x,
        comb_y,
        p0=[0.35, 0.6, 0.043],
        sigma=comb_ey,
        absolute_sigma=True,
    )
    y_pred = cosine_fringe_min(unq_x, *popt)
    dof = max(len(unq_x) - 3, 1)
    chi2 = np.sum(((comb_y - y_pred) / comb_ey) ** 2)
    chi2r = float(chi2 / dof)

    perr = np.sqrt(np.diag(pcov)) * np.sqrt(max(1.0, chi2r))
    x_opt = float(popt[2] % 1.0)

    return ZCorrResult(
        rid=rid,
        z_corr_turns=unq_x,
        error=comb_y,
        error_err=comb_ey,
        optimal_z_corr=x_opt,
        optimal_z_corr_err=float(perr[2]),
        offset=float(popt[0]),
        contrast=float(popt[1]),
        chi2r=chi2r,
    )


def analyze_branch_phase(rid: int = 110252) -> BranchPhaseResult:
    """Analyze Raman recovery branch optical phase calibration (RID 110252)."""
    exp = load_experiment(rid)
    x = exp.axes["rb_qec.RamanRecovery.branch_phase"]
    y = exp.channels["Error"]
    trials = get_trials_per_repeat(exp, default=50)
    unq_x, comb_y, comb_ey, _ = combine_binomial_points(x, y, trials)

    popt, pcov = curve_fit(
        cosine_fringe_min,
        unq_x,
        comb_y,
        p0=[0.2, 0.3, 0.734],
        sigma=comb_ey,
        absolute_sigma=True,
    )
    y_pred = cosine_fringe_min(unq_x, *popt)
    dof = max(len(unq_x) - 3, 1)
    chi2 = np.sum(((comb_y - y_pred) / comb_ey) ** 2)
    chi2r = float(chi2 / dof)

    perr = np.sqrt(np.diag(pcov)) * np.sqrt(max(1.0, chi2r))
    x_opt = float(popt[2] % 1.0)

    return BranchPhaseResult(
        rid=rid,
        branch_phase_turns=unq_x,
        error=comb_y,
        error_err=comb_ey,
        optimal_branch_phase=x_opt,
        optimal_branch_phase_err=float(perr[2]),
        offset=float(popt[0]),
        contrast=float(popt[1]),
        chi2r=chi2r,
    )
