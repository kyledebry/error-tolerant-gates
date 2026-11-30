"""Analysis of single-beam J_z^2 light shift Rabi oscillations (one ion: RIDs 107226, 107228; two ions: 107333, 107334).

In these experiments, a single Raman beam (Raman 0 or Raman 1) induces a differential AC
Stark shift on the 40Ca+ D_5/2 manifold described by the effective interaction Hamiltonian:
    H = \\hbar \\chi \\hat{J}_z^2 = 3 \\hbar \\Omega \\hat{J}_z^2

Experiment sequence:
  1. Optical pumping and 729 nm laser pulse prepare the state in |-5/2> along z.
  2. An RF rotation by pi/2 rotates |-5/2>_z into |-5/2>_x (the -5/2 eigenstate of J_x).
  3. The single Raman beam interaction H ~ J_z^2 is applied for duration t = int_time_pi * pi_time.
     A spin echo (RF pi pulse) is applied at the midpoint to cancel linear Zeeman and linear
     light shifts (J_z -> -J_z), while the quadratic shift J_z^2 -> (-J_z)^2 = J_z^2 is preserved.
  4. An RF rotation rotates |-5/2>_x back to |-5/2>_z.
  5. 729 nm deshelving and fluorescence readout measure the population in |-5/2>_x.

Model and noise:
  The population in |-5/2>_x under H = \\hbar \\chi \\hat{J}_z^2 without noise is:
    P(t) = |< -5/2_x | exp(-i \\chi J_z^2 t) | -5/2_x >|^2
         = 1/256 [126 + 100 cos(2 \\chi t) + 10 cos(4 \\chi t) + 20 cos(6 \\chi t)]
         = 1/256 [126 + 100 cos(6 \\Omega t) + 10 cos(12 \\Omega t) + 20 cos(18 \\Omega t)]
  where \\chi = 3 \\Omega.

  1 turn is defined as the first time the population returns to 100%, which occurs when:
    2 \\chi t_1turn = 2 \\pi  =>  \\chi t_1turn = \\pi  (or 6 \\Omega t_1turn = 2 \\pi => \\Omega t_1turn = \\pi / 3).
  Since 1 turn = 2 pi times:
    t_pi = t_1turn / 2 = \\pi / (2 \\chi) = \\pi / (6 \\Omega).

  Shot-to-shot Rabi frequency fluctuations \\delta\\Omega ~ N(0, \\sigma_\\Omega^2) damp each
  Fourier harmonic cos(n \\Omega t) by exp(-1/2 n^2 \\sigma_\\Omega^2 t^2):
    - cos(6 \\Omega t)   ->  cos(6 \\Omega t) exp(-18 \\sigma_\\Omega^2 t^2)
    - cos(12 \\Omega t)  ->  cos(12 \\Omega t) exp(-72 \\sigma_\\Omega^2 t^2)
    - cos(18 \\Omega t)  ->  cos(18 \\Omega t) exp(-162 \\sigma_\\Omega^2 t^2)

  This allows extracting the relative Rabi frequency noise \\sigma_\\Omega / \\Omega and
  generating a function to evaluate rotation angle error vs pulse duration for the
  logical gate error budget.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import h5py
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import beta

from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

DEFAULT_NOMINAL_PI_TIMES = {
    107226: 8.712020601879832e-06,
    107228: 7.490289196604748e-06,
    107333: 8.347001395473026e-06,
    107334: 7.537085550869124e-06,
}

BEAM_NAMES = {
    107226: "Raman0",
    107228: "Raman1",
    107333: "Raman0",
    107334: "Raman1",
}


def clopper_pearson_uncertainty(k: int, n: int, alpha: float = 0.3173) -> float:
    """Compute 68.27% (1-sigma) Clopper-Pearson binomial uncertainty for k successes in n trials."""
    if n <= 0:
        return 0.0
    k = max(0, min(int(round(k)), n))
    lo = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return (hi - lo) / 2.0


def pool_rabi_points(
    run: NDScanRun,
    trials_per_repeat: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool multiple repeats of each scan point into combined binomial trials.

    Parameters:
        run: NDScanRun object containing raw_axes and raw_channels.
        trials_per_repeat: Number of detection trials per repeat point. If None,
            automatically extracted from run parameters (e.g. n_trials = 50 or 100),
            defaulting to 100 if unspecified.

    Returns:
        Tuple of (unq_x, p_mean, p_err, n_trials, k_bright):
            - unq_x: Sorted array of unique scan axis values (in nominal pi times).
            - p_mean: Pooled bright probability per unique point.
            - p_err: 1-sigma Clopper-Pearson binomial uncertainty per point.
            - n_trials: Total trials per point (e.g. 10 repeats * 50 = 500).
            - k_bright: Total integer bright counts per point.
    """
    if trials_per_repeat is None:
        for k in ["raman_rabi_ndscan.RamanRabiND.n_trials", "n_trials", "num_shots"]:
            if k in run.params:
                try:
                    trials_per_repeat = int(round(float(run.params[k])))
                    break
                except (ValueError, TypeError):
                    pass
    if trials_per_repeat is None:
        trials_per_repeat = 100

    x_raw = run.raw_axes.get("axis_0", run.axes.get("axis_0"))
    y_raw = run.raw_channels.get("P_avg", run.channels.get("P_avg"))

    if x_raw is None or y_raw is None:
        raise ValueError(f"Run {run.rid} missing required axis_0 or channel P_avg")

    unq_x = np.sort(np.unique(x_raw))
    p_mean = np.zeros_like(unq_x, dtype=float)
    p_err = np.zeros_like(unq_x, dtype=float)
    n_trials = np.zeros_like(unq_x, dtype=int)
    k_bright = np.zeros_like(unq_x, dtype=int)

    for i, ux in enumerate(unq_x):
        mask = np.isclose(x_raw, ux, atol=1e-5)
        repeats = y_raw[mask]
        num_reps = len(repeats)
        total_n = num_reps * trials_per_repeat
        mean_p = float(np.mean(repeats))
        total_k = int(round(mean_p * total_n))

        p_mean[i] = mean_p
        n_trials[i] = total_n
        k_bright[i] = total_k
        p_err[i] = clopper_pearson_uncertainty(total_k, total_n)

    return unq_x, p_mean, p_err, n_trials, k_bright


def jz2_rabi_model(
    t: Union[float, np.ndarray],
    Omega: float,
    sigma_Omega: float,
    t0: float,
    A: float,
    y_inf: float,
) -> Union[float, np.ndarray]:
    """Theoretical flopping curve under J_z^2 interaction with shot-to-shot Rabi frequency noise.

    Parameters:
        t: Time or scan parameter (same units as Omega^-1).
        Omega: Fundamental flopping parameter (rad / unit time).
        sigma_Omega: Shot-to-shot standard deviation of Omega (rad / unit time).
        t0: Time offset (delay / dead time).
        A: Contrast scaling parameter (SPAM contrast).
        y_inf: Asymptotic baseline as t -> infty (nominally ~ 126/256 * A + offset).

    Returns:
        Evaluated bright probability.
    """
    t_arr = np.asarray(t, dtype=float)
    dt = np.maximum(t_arr - t0, 0.0)

    osc = (
        100.0 * np.cos(6.0 * Omega * dt) * np.exp(-18.0 * (sigma_Omega * dt) ** 2)
        + 10.0 * np.cos(12.0 * Omega * dt) * np.exp(-72.0 * (sigma_Omega * dt) ** 2)
        + 20.0 * np.cos(18.0 * Omega * dt) * np.exp(-162.0 * (sigma_Omega * dt) ** 2)
    )
    val = y_inf + (A / 256.0) * osc
    if np.isscalar(t):
        return float(np.clip(val, 0.0, 1.0))
    return np.clip(val, 0.0, 1.0)


@dataclass
class Jz2RabiFitResult:
    """Structured results from fitting a single-beam J_z^2 Rabi flopping dataset."""

    rid: int
    beam_name: str
    nominal_pi_time_s: float
    nominal_pi_time_us: float

    # Fitted pi time: t_pi = pi / (6 * Omega_phys) = t_1turn / 2
    fitted_pi_time_s: float
    fitted_pi_time_err_s: float
    fitted_pi_time_us: float
    fitted_pi_time_err_us: float

    # 1 turn duration: 1 turn = 2 pi times (first time population returns to 100%)
    nominal_turn_time_us: float
    fitted_turn_time_us: float
    fitted_turn_time_err_us: float

    # Dimensionless fit parameters (where t is measured in nominal pi times)
    Omega_dim: float
    Omega_dim_err: float
    sigma_Omega_dim: float
    sigma_Omega_dim_err: float
    t0_dim: float
    t0_dim_err: float
    A: float
    A_err: float
    y_inf: float
    y_inf_err: float

    # Physical parameters in SI units
    Omega_phys: float          # Fundamental Rabi frequency (rad/s)
    Omega_phys_err: float
    sigma_Omega_phys: float    # Shot-to-shot Rabi frequency noise (rad/s)
    sigma_Omega_phys_err: float
    chi: float                 # Light shift coupling constant chi = 3 * Omega_phys (rad/s)
    chi_err: float
    sigma_chi: float           # Coupling constant noise sigma_chi = 3 * sigma_Omega_phys (rad/s)
    sigma_chi_err: float
    t0_s: float                # Dead time / offset (s)
    t0_err_s: float

    # Relative shot-to-shot noise metrics
    relative_rabi_noise: float         # sigma_Omega / Omega = sigma_chi / chi
    relative_rabi_noise_err: float
    relative_rabi_noise_ppm: float     # in parts-per-million (ppm)
    relative_rabi_noise_err_ppm: float

    # Fit statistics
    chi2: float
    dof: int
    chi2_red: float
    cov: Optional[np.ndarray] = None

    # Pooled experimental points
    unq_x: Optional[np.ndarray] = None         # Nominal pi times
    pulse_time_us: Optional[np.ndarray] = None # Physical pulse durations (µs)
    p_mean: Optional[np.ndarray] = None        # Pooled bright probability
    p_err: Optional[np.ndarray] = None         # 1-sigma Clopper-Pearson uncertainty
    n_trials_per_point: int = 1000


@dataclass
class CombinedJz2RabiAnalysis:
    """Combined analysis results for single- and two-ion Raman J_z^2 Rabi flopping."""

    raman0: Jz2RabiFitResult
    raman1: Jz2RabiFitResult
    raman0_single: Optional[Jz2RabiFitResult] = None
    raman1_single: Optional[Jz2RabiFitResult] = None
    delta0: Optional[float] = None
    delta0_err: Optional[float] = None
    delta1: Optional[float] = None
    delta1_err: Optional[float] = None
    epsilon_two_photon: Optional[float] = None
    epsilon_two_photon_err: Optional[float] = None


def analyze_jz2_rabi_experiment(
    run_or_rid: Union[int, NDScanRun],
    figure_id: Optional[str] = "supplement.bell_state_budget_table",
    trials_per_repeat: Optional[int] = None,
) -> Jz2RabiFitResult:
    """Analyze a single-beam J_z^2 flopping experiment run (e.g. RID 107226 or RID 107228).

    Parameters:
        run_or_rid: ARTIQ Run ID or pre-loaded NDScanRun.
        figure_id: Target figure ID for registry provenance tracking.
        trials_per_repeat: Number of detection trials per repeat point (default: auto-detected
            from run parameters, e.g. 50 or 100).

    Returns:
        Jz2RabiFitResult with calibrated physical parameters and rotation angle error method.
    """
    if isinstance(run_or_rid, int):
        run = load_experiment(run_or_rid, figure_id=figure_id, sort_by_axis=False)
    else:
        run = run_or_rid

    rid = int(run.rid)
    beam_name = run.params.get("raman_rabi_ndscan.RamanRabiND.beam", BEAM_NAMES.get(rid, "UnknownBeam"))
    if not isinstance(beam_name, str) or not beam_name:
        beam_name = BEAM_NAMES.get(rid, "UnknownBeam")

    # Read nominal pi time from HDF5 archive if available, fallback to calibrated constants
    nominal_pi_time_s = DEFAULT_NOMINAL_PI_TIMES.get(rid, 8.0e-6)
    if hasattr(run, "file_path") and Path(run.file_path).exists():
        try:
            with h5py.File(run.file_path, "r") as hf:
                if "archive" in hf:
                    arch = hf["archive"]
                    if (beam_name == "Raman0" or rid in (107226, 107333)) and "lines.raman0.pi_time" in arch:
                        nominal_pi_time_s = float(arch["lines.raman0.pi_time"][()])
                    elif (beam_name == "Raman1" or rid in (107228, 107334)) and "lines.raman1.pi_time" in arch:
                        nominal_pi_time_s = float(arch["lines.raman1.pi_time"][()])
        except Exception:
            pass

    nominal_pi_time_us = nominal_pi_time_s * 1e6

    # Pool repeats into combined trials per point
    unq_x, p_mean, p_err, n_trials, _ = pool_rabi_points(run, trials_per_repeat=trials_per_repeat)
    pulse_time_us = unq_x * nominal_pi_time_us

    # Initial parameter guess: Omega ~ pi/6 (since 1 turn = 2 pi times => Omega * 2 = pi/3 => Omega = pi/6)
    p0 = [np.pi / 6.0, 0.002, 0.0, 0.95, 0.50]
    bounds = (
        [np.pi / 7.0, 0.0, -0.2, 0.7, 0.3],
        [np.pi / 5.0, 0.05, 0.2, 1.05, 0.7],
    )

    popt, pcov = curve_fit(
        jz2_rabi_model,
        unq_x,
        p_mean,
        sigma=p_err,
        p0=p0,
        bounds=bounds,
        absolute_sigma=True,
    )
    perr = np.sqrt(np.diag(pcov))

    Omega_dim, sigma_Omega_dim, t0_dim, A, y_inf = popt
    Omega_dim_err, sigma_Omega_dim_err, t0_dim_err, A_err, y_inf_err = perr

    # Calculate degrees of freedom and reduced chi-squared
    residuals = p_mean - jz2_rabi_model(unq_x, *popt)
    chi2 = float(np.sum((residuals / p_err) ** 2))
    dof = len(unq_x) - len(popt)
    chi2_red = chi2 / max(1, dof)

    # Physical parameters in SI units
    Omega_phys = Omega_dim / nominal_pi_time_s
    Omega_phys_err = Omega_dim_err / nominal_pi_time_s
    sigma_Omega_phys = sigma_Omega_dim / nominal_pi_time_s
    sigma_Omega_phys_err = sigma_Omega_dim_err / nominal_pi_time_s

    # Coupling constant chi = 3 * Omega_phys
    chi = 3.0 * Omega_phys
    chi_err = 3.0 * Omega_phys_err
    sigma_chi = 3.0 * sigma_Omega_phys
    sigma_chi_err = 3.0 * sigma_Omega_phys_err

    # Dead time offset in seconds
    t0_s = t0_dim * nominal_pi_time_s
    t0_err_s = t0_dim_err * nominal_pi_time_s

    # Relative Rabi frequency noise
    relative_rabi_noise = float(sigma_Omega_dim / Omega_dim)
    relative_rabi_noise_err = float(
        relative_rabi_noise * np.sqrt((sigma_Omega_dim_err / sigma_Omega_dim) ** 2 + (Omega_dim_err / Omega_dim) ** 2)
    )
    relative_rabi_noise_ppm = relative_rabi_noise * 1e6
    relative_rabi_noise_err_ppm = relative_rabi_noise_err * 1e6

    # Nominal 1 turn = 2 pi times
    nominal_turn_time_us = 2.0 * nominal_pi_time_us

    # Fitted pi time: t_pi = pi / (6 * Omega_phys)
    fitted_pi_time_s = np.pi / (6.0 * Omega_phys)
    fitted_pi_time_err_s = (np.pi / (6.0 * (Omega_phys ** 2))) * Omega_phys_err
    fitted_pi_time_us = fitted_pi_time_s * 1e6
    fitted_pi_time_err_us = fitted_pi_time_err_s * 1e6

    # Fitted 1 turn duration: 1 turn = 2 pi times
    fitted_turn_time_us = 2.0 * fitted_pi_time_us
    fitted_turn_time_err_us = 2.0 * fitted_pi_time_err_us

    return Jz2RabiFitResult(
        rid=rid,
        beam_name=beam_name,
        nominal_pi_time_s=nominal_pi_time_s,
        nominal_pi_time_us=nominal_pi_time_us,
        fitted_pi_time_s=fitted_pi_time_s,
        fitted_pi_time_err_s=fitted_pi_time_err_s,
        fitted_pi_time_us=fitted_pi_time_us,
        fitted_pi_time_err_us=fitted_pi_time_err_us,
        nominal_turn_time_us=nominal_turn_time_us,
        fitted_turn_time_us=fitted_turn_time_us,
        fitted_turn_time_err_us=fitted_turn_time_err_us,
        Omega_dim=Omega_dim,
        Omega_dim_err=Omega_dim_err,
        sigma_Omega_dim=sigma_Omega_dim,
        sigma_Omega_dim_err=sigma_Omega_dim_err,
        t0_dim=t0_dim,
        t0_dim_err=t0_dim_err,
        A=A,
        A_err=A_err,
        y_inf=y_inf,
        y_inf_err=y_inf_err,
        Omega_phys=Omega_phys,
        Omega_phys_err=Omega_phys_err,
        sigma_Omega_phys=sigma_Omega_phys,
        sigma_Omega_phys_err=sigma_Omega_phys_err,
        chi=chi,
        chi_err=chi_err,
        sigma_chi=sigma_chi,
        sigma_chi_err=sigma_chi_err,
        t0_s=t0_s,
        t0_err_s=t0_err_s,
        relative_rabi_noise=relative_rabi_noise,
        relative_rabi_noise_err=relative_rabi_noise_err,
        relative_rabi_noise_ppm=relative_rabi_noise_ppm,
        relative_rabi_noise_err_ppm=relative_rabi_noise_err_ppm,
        chi2=chi2,
        dof=dof,
        chi2_red=chi2_red,
        cov=pcov,
        unq_x=unq_x,
        pulse_time_us=pulse_time_us,
        p_mean=p_mean,
        p_err=p_err,
        n_trials_per_point=int(n_trials[0]) if len(n_trials) > 0 else 500,
    )


def calculate_unequal_illumination_from_fits(
    single_fit: Jz2RabiFitResult,
    two_ion_fit: Jz2RabiFitResult,
) -> Dict[str, float]:
    """Calculate beam intensity difference from additional 2-ion decoherence beyond 1-ion decoherence.

    Parameters:
        single_fit: Jz2RabiFitResult for single-ion flopping (num_ions=1).
        two_ion_fit: Jz2RabiFitResult for two-ion flopping (num_ions=2).

    Returns:
        Dict containing:
            - 'epsilon': Single-beam Rabi asymmetry parameter epsilon = sqrt(sigma_2^2 - sigma_1^2).
            - 'epsilon_err': Propagated 1-sigma uncertainty of epsilon.
            - 'delta': Fractional intensity difference delta = 2*epsilon / (1 - epsilon).
            - 'delta_err': Propagated 1-sigma uncertainty of delta.
            - 'sigma_two_ion': Relative noise of two-ion scan.
            - 'sigma_two_ion_err': Uncertainty of two-ion relative noise.
            - 'sigma_single': Relative noise of single-ion scan.
            - 'sigma_single_err': Uncertainty of single-ion relative noise.
    """
    sig2 = two_ion_fit.relative_rabi_noise
    sig2_err = two_ion_fit.relative_rabi_noise_err
    sig1 = single_fit.relative_rabi_noise
    sig1_err = single_fit.relative_rabi_noise_err

    diff = sig2**2 - sig1**2
    if diff <= 0:
        raise ValueError(
            f"Two-ion decoherence ({sig2:.6f}) does not exceed single-ion decoherence ({sig1:.6f})"
        )
    eps = float(np.sqrt(diff))
    eps_err = float(np.sqrt((sig2 * sig2_err)**2 + (sig1 * sig1_err)**2) / eps)
    delta = float(2.0 * eps / (1.0 - eps))
    delta_err = float((2.0 / ((1.0 - eps)**2)) * eps_err)
    return {
        "epsilon": eps,
        "epsilon_err": eps_err,
        "delta": delta,
        "delta_err": delta_err,
        "sigma_two_ion": sig2,
        "sigma_two_ion_err": sig2_err,
        "sigma_single": sig1,
        "sigma_single_err": sig1_err,
    }


def analyze_jz2_rabi_four_runs(
    rid_raman0_single: int = 107226,
    rid_raman1_single: int = 107228,
    rid_raman0_two: int = 107333,
    rid_raman1_two: int = 107334,
    figure_id: Optional[str] = "supplement.bell_state_budget_table",
    trials_per_repeat: Optional[int] = None,
) -> CombinedJz2RabiAnalysis:
    """Analyze both single-ion and two-ion runs for both Raman beams and compute unequal illumination.

    Parameters:
        rid_raman0_single: Run ID for Raman Beam 0, 1 ion (default: 107226).
        rid_raman1_single: Run ID for Raman Beam 1, 1 ion (default: 107228).
        rid_raman0_two: Run ID for Raman Beam 0, 2 ions (default: 107333).
        rid_raman1_two: Run ID for Raman Beam 1, 2 ions (default: 107334).
        figure_id: Target figure ID.
        trials_per_repeat: Detection trials per repeat point.

    Returns:
        CombinedJz2RabiAnalysis container with all 4 fit results and unequal illumination metrics.
    """
    res_s0 = analyze_jz2_rabi_experiment(rid_raman0_single, figure_id=figure_id, trials_per_repeat=trials_per_repeat)
    res_s1 = analyze_jz2_rabi_experiment(rid_raman1_single, figure_id=figure_id, trials_per_repeat=trials_per_repeat)
    res_t0 = analyze_jz2_rabi_experiment(rid_raman0_two, figure_id=figure_id, trials_per_repeat=trials_per_repeat)
    res_t1 = analyze_jz2_rabi_experiment(rid_raman1_two, figure_id=figure_id, trials_per_repeat=trials_per_repeat)

    ui0 = calculate_unequal_illumination_from_fits(res_s0, res_t0)
    ui1 = calculate_unequal_illumination_from_fits(res_s1, res_t1)

    # Combined two-photon asymmetry: r = sqrt((1 + delta0) * (1 + delta1))
    delta0, delta0_err = ui0["delta"], ui0["delta_err"]
    delta1, delta1_err = ui1["delta"], ui1["delta_err"]
    r = np.sqrt((1.0 + delta0) * (1.0 + delta1))
    eps_two_photon = float((r - 1.0) / (r + 1.0))

    dr_d0 = 0.5 * np.sqrt((1.0 + delta1) / (1.0 + delta0))
    dr_d1 = 0.5 * np.sqrt((1.0 + delta0) / (1.0 + delta1))
    deps_dr = 2.0 / ((r + 1.0)**2)
    deps_two_photon = float(deps_dr * np.sqrt((dr_d0 * delta0_err)**2 + (dr_d1 * delta1_err)**2))

    return CombinedJz2RabiAnalysis(
        raman0=res_t0,
        raman1=res_t1,
        raman0_single=res_s0,
        raman1_single=res_s1,
        delta0=delta0,
        delta0_err=delta0_err,
        delta1=delta1,
        delta1_err=delta1_err,
        epsilon_two_photon=eps_two_photon,
        epsilon_two_photon_err=deps_two_photon,
    )
