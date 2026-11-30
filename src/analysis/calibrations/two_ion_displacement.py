"""Two-ion displacement rates analysis and ion spacing extraction.

Analyzes experimental two-ion spatial displacement rates for axial center-of-mass (COM)
and Stretch modes under a state-dependent force (SDF) as a function of axial trap secular frequency.
Fits a joint non-linear model to extract the effective Raman beam projection wavelength lambda_eff
and the overall displacement amplitude A.

Displacement rates are fitted here from the shelving populations versus displacement-pulse
duration of the MotionalCoherentStateAlphaVsPulseTime runs of the 2026-08-23/24 trap-frequency
scan (RIDs 99590-99710); data/inputs/two_ion_displacement_runs.json lists the runs and the
COM frequency of each trap setting. A rate consistent with zero (the stretch mode at 1.614 MHz,
next to a stretch node) is reported as a 95 % upper limit and left out of the joint fit.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from config import DATA_DIR, RESULTS_DIR
from src.data.loader import load_experiment

RUNS_FILE = DATA_DIR / "inputs" / "two_ion_displacement_runs.json"
FIGURE_ID = "supplement.fig_two_ion_displacement_rates"

# Physical constants (SI units)
QE = 1.602176634e-19                         # Elementary charge (C)
EPS0 = 8.8541878128e-12                      # Vacuum permittivity (F/m)
AMU = 1.66053906660e-27                      # Atomic mass unit (kg)
M_CA40 = 39.96259098 * AMU                   # 40Ca+ ion mass (kg)
F_REF = 1.8e6                                # Reference frequency for amplitude normalization (Hz)
LAMBDA_NOM = 858.8e-9 / np.sqrt(2)           # Nominal Raman SDF effective wavelength (m)


def freq_to_distance(f_com_hz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Calculate equilibrium 2-ion distance d from axial COM secular frequency.

    d = (e^2 / (2 * pi * eps0 * m * omega_com^2))^(1/3)
    """
    omega = 2.0 * np.pi * f_com_hz
    return (QE**2 / (2.0 * np.pi * EPS0 * M_CA40 * omega**2)) ** (1.0 / 3.0)


def distance_to_freq(d_m: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Invert equilibrium 2-ion distance d to axial COM secular frequency f_COM.

    f_com = (1 / 2pi) * sqrt(e^2 / (2 * pi * eps0 * m * d^3))
    """
    omega = np.sqrt(QE**2 / (2.0 * np.pi * EPS0 * M_CA40 * d_m**3))
    return omega / (2.0 * np.pi)


def f_mhz_to_d_um(f_mhz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert COM frequency in MHz to inter-ion distance in micrometers."""
    f_hz = np.asarray(f_mhz, dtype=float) * 1e6
    return freq_to_distance(f_hz) * 1e6


def d_um_to_f_mhz(d_um: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert inter-ion distance in micrometers to COM frequency in MHz."""
    d_m = np.maximum(np.asarray(d_um, dtype=float), 1e-3) * 1e-6
    return distance_to_freq(d_m) / 1e6


def com_displacement_rate(
    f_com_hz: Union[float, np.ndarray],
    A: float,
    lambda_eff: float,
) -> Union[float, np.ndarray]:
    """Evaluate theoretical COM displacement rate Omega_COM.

    Omega_COM = A * sqrt(f_ref / f_COM) * |cos(pi * d / lambda_eff)|
    """
    d = freq_to_distance(f_com_hz)
    return A * np.sqrt(F_REF / f_com_hz) * np.abs(np.cos(np.pi * d / lambda_eff))


def stretch_displacement_rate(
    f_com_hz: Union[float, np.ndarray],
    A: float,
    lambda_eff: float,
) -> Union[float, np.ndarray]:
    """Evaluate theoretical Stretch displacement rate Omega_Str.

    Omega_Str = (A / 3^(1/4)) * sqrt(f_ref / f_COM) * |sin(pi * d / lambda_eff)|
    """
    d = freq_to_distance(f_com_hz)
    return (A / (3.0**0.25)) * np.sqrt(F_REF / f_com_hz) * np.abs(np.sin(np.pi * d / lambda_eff))


def find_nodes(
    lambda_eff: float,
    f_min_hz: float,
    f_max_hz: float,
) -> Tuple[List[float], List[float]]:
    """Find COM and Stretch node frequencies in Hz within [f_min_hz, f_max_hz].

    COM nodes occur where cos(pi * d / lambda_eff) = 0 => d / lambda_eff = n + 1/2.
    Stretch nodes occur where sin(pi * d / lambda_eff) = 0 => d / lambda_eff = n.
    """
    d_max = float(freq_to_distance(f_min_hz))
    d_min = float(freq_to_distance(f_max_hz))

    ratio_min = d_min / lambda_eff
    ratio_max = d_max / lambda_eff

    k_min = int(np.floor(ratio_min * 2))
    k_max = int(np.ceil(ratio_max * 2))

    com_nodes = []
    str_nodes = []

    for k in range(k_min, k_max + 1):
        ratio = k / 2.0
        d_val = ratio * lambda_eff
        if d_min <= d_val <= d_max:
            f_val = float(distance_to_freq(d_val))
            if k % 2 == 1:
                com_nodes.append(f_val)
            else:
                str_nodes.append(f_val)

    return sorted(com_nodes), sorted(str_nodes)


@dataclass
class DisplacementFitResult:
    """Results from joint non-linear least squares fit of 2-ion displacement rates."""

    A: float
    A_err: float
    lambda_eff: float
    lambda_eff_err: float
    lambda_nom: float
    lambda_ratio: float
    lambda_ratio_err: float
    f_com_mhz: np.ndarray
    com_rate: np.ndarray
    com_err: np.ndarray
    str_rate: np.ndarray
    str_err: np.ndarray
    com_nodes_mhz: List[float]
    str_nodes_mhz: List[float]
    com_upper: np.ndarray  # 95 % upper limit where the rate is consistent with zero, else NaN
    str_upper: np.ndarray

    def eval_com(self, f_mhz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluate fitted COM displacement rate for frequency in MHz."""
        return com_displacement_rate(np.asarray(f_mhz, dtype=float) * 1e6, self.A, self.lambda_eff)

    def eval_stretch(self, f_mhz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluate fitted Stretch displacement rate for frequency in MHz."""
        return stretch_displacement_rate(np.asarray(f_mhz, dtype=float) * 1e6, self.A, self.lambda_eff)

    def to_dict(self) -> Dict:
        """Convert results to JSON-serializable dictionary."""
        return {
            "A_s-1": self.A,
            "A_err_s-1": self.A_err,
            "lambda_eff_m": self.lambda_eff,
            "lambda_eff_err_m": self.lambda_eff_err,
            "lambda_eff_nm": self.lambda_eff * 1e9,
            "lambda_eff_err_nm": self.lambda_eff_err * 1e9,
            "lambda_nom_m": self.lambda_nom,
            "lambda_nom_nm": self.lambda_nom * 1e9,
            "lambda_ratio": self.lambda_ratio,
            "lambda_ratio_err": self.lambda_ratio_err,
            "com_nodes_mhz": self.com_nodes_mhz,
            "str_nodes_mhz": self.str_nodes_mhz,
            "n_points": len(self.f_com_mhz),
            "n_rates_fitted": int(np.sum(np.isfinite(self.com_err)) + np.sum(np.isfinite(self.str_err))),
            "upper_limits_s-1": [
                {"mode": mode, "com_frequency_mhz": float(f), "rate_upper_95_s-1": float(u)}
                for mode, uppers in (("COM", self.com_upper), ("Stretch", self.str_upper))
                for f, u in zip(self.f_com_mhz, uppers) if np.isfinite(u)
            ],
        }


UPPER_LIMIT_DCHI2 = 3.84  # Delta chi^2 defining the 95 % upper limit on a rate consistent with zero


@dataclass(frozen=True)
class ShelvingScan:
    """Shelving readout of one MotionalCoherentStateAlphaVsPulseTime run.

    At each displacement-pulse duration the ions are shelved by repeated blue-sideband pulses
    and detected; the shelved fraction k/N estimates 1 - P(n=0) = 1 - exp(-|alpha|^2).
    The inner sideband-angle subscan does not change the shelving sequence, so its points are
    repeats and are pooled (N = subscan points x trials per point).
    """

    rid: int
    pulse_time_s: np.ndarray
    n_shelved: np.ndarray
    n_trials: int


def load_shelving_scan(rid: int) -> ShelvingScan:
    run = load_experiment(int(rid), figure_id=FIGURE_ID)
    pulse_time = np.asarray(run.raw_axes["axis_0"], dtype=float)
    shelved = np.asarray(run.raw_channels["shelved_avg"], dtype=float)
    (trials,) = [v for k, v in run.raw_overrides.items() if k.endswith(".trials")]
    n_trials = shelved.shape[1] * int(trials[0]["value"])
    # Pooled count, rounded down from the mean shelved fraction as in the experiment's analysis.
    n_shelved = np.array([int(np.mean(row) * n_trials) for row in shelved])
    return ShelvingScan(int(rid), pulse_time, n_shelved, n_trials)


def shelving_alpha(n_shelved: np.ndarray, n_trials: int) -> Tuple[np.ndarray, np.ndarray]:
    """|alpha| = sqrt(-ln(1 - k/N)) and its error propagated from the 1-sigma Clopper-Pearson
    interval of k/N."""
    from src.analysis.single_qubit.clifford_rb import binom_onesided

    alpha, err = [], []
    for k in n_shelved:
        p, p_err = binom_onesided(int(k), int(n_trials))
        p_ground = 1.0 - p
        a = np.sqrt(-np.log(p_ground))
        alpha.append(a)
        err.append(p_err / (2.0 * a * p_ground))
    return np.array(alpha), np.array(err)


def alpha_vs_pulse_time(t: np.ndarray, rate: float, alpha0: float) -> np.ndarray:
    """|alpha|(t) = sqrt(alpha0^2 + (rate t)^2): resonant displacement added in quadrature to a
    residual alpha0 that absorbs the shelved fraction at t = 0."""
    return np.sqrt(alpha0**2 + (rate * t) ** 2)


@dataclass(frozen=True)
class RateFit:
    """Displacement rate (s^-1) of one run. ``is_upper_limit`` marks a rate consistent with zero
    (Delta chi^2 at rate 0 below 1): ``rate`` is then the minimum of the profiled chi^2, ``err``
    is NaN and ``upper`` is the 95 % upper limit (NaN for a fitted value)."""

    rid: int
    rate: float
    err: float
    chi2: float
    chi2_at_zero: float
    upper: float
    is_upper_limit: bool


def profile_chi2(rate: float, t: np.ndarray, alpha: np.ndarray, err: np.ndarray) -> float:
    """chi^2 of ``alpha_vs_pulse_time`` at fixed rate, minimized over alpha0."""
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(
        lambda a0: np.sum(((alpha_vs_pulse_time(t, rate, abs(a0)) - alpha) / err) ** 2),
        bounds=(0.0, 3.0), method="bounded", options={"xatol": 1e-10},
    )
    return float(res.fun)


def fit_displacement_rate(scan: ShelvingScan) -> RateFit:
    """Weighted least-squares fit of |alpha|(t) with rate, alpha0 >= 0.

    Starts from the experiment's online-analysis guess (alpha0 from the smallest |alpha|, rate
    from the largest). Because the model depends on rate^2, the linearized error diverges when
    the best rate is at zero; the rate is then judged from the chi^2 profiled over alpha0. If
    rate 0 lies within Delta chi^2 < 1 of the minimum, the 95 % upper limit (Delta chi^2 = 3.84
    above the profile minimum) is reported instead of a value.
    """
    from scipy.optimize import brentq, minimize_scalar

    t = scan.pulse_time_s
    alpha, err = shelving_alpha(scan.n_shelved, scan.n_trials)
    a0_guess = float(np.min(alpha))
    amp = np.sqrt(max(0.0, float(np.max(alpha)) ** 2 - a0_guess**2))
    t_peak = float(t[np.argmax(alpha)])
    rate_guess = amp / t_peak if t_peak > 0 else amp
    popt, pcov = curve_fit(
        alpha_vs_pulse_time, t, alpha, sigma=err, absolute_sigma=True,
        p0=(rate_guess, a0_guess), bounds=([0, 0], [np.inf, np.inf]),
    )
    rate = float(popt[0])
    chi2 = float(np.sum(((alpha_vs_pulse_time(t, *popt) - alpha) / err) ** 2))

    profile = lambda r: profile_chi2(r, t, alpha, err)
    chi2_zero = profile(0.0)
    if chi2_zero - chi2 >= 1.0:
        return RateFit(scan.rid, rate, float(np.sqrt(pcov[0, 0])), chi2, chi2_zero, np.nan, False)

    scale = 1.0 / float(np.max(t))  # rate that adds |alpha| = 1 over the scan
    best = minimize_scalar(profile, bounds=(0.0, scale), method="bounded", options={"xatol": 1e-3})
    rate_best, chi2_min = (float(best.x), float(best.fun)) if best.fun < chi2_zero else (0.0, chi2_zero)
    upper = brentq(lambda r: profile(r) - chi2_min - UPPER_LIMIT_DCHI2, rate_best, 10 * scale, xtol=1e-6)
    return RateFit(scan.rid, rate_best, np.nan, chi2_min, chi2_zero, float(upper), True)


def load_displacement_rates(runs_file: Path = RUNS_FILE) -> pd.DataFrame:
    """COM and stretch displacement rates (s^-1) with 1-sigma errors versus COM frequency.

    Each rate is fitted from the run's shelving populations versus displacement-pulse duration
    (``fit_displacement_rate``). A rate consistent with zero has NaN error and its 95 % upper
    limit in ``<mode>_upper_s-1`` (NaN for fitted values).
    """
    rows = []
    for point in json.loads(Path(runs_file).read_text())["points"]:
        row = {"COM_freq_MHz": float(point["com_frequency_mhz"])}
        for label, key in (("COM", "com_drive_rid"), ("Stretch", "stretch_drive_rid")):
            fit = fit_displacement_rate(load_shelving_scan(int(point[key])))
            row[f"{label}_rid"] = fit.rid
            row[f"{label}_rate_s-1"] = fit.rate
            row[f"{label}_err_s-1"] = fit.err
            row[f"{label}_upper_s-1"] = fit.upper
        rows.append(row)
    return pd.DataFrame(rows)


def fit_two_ion_displacement(
    f_node_range: Tuple[float, float] = (1.58e6, 2.14e6),
) -> DisplacementFitResult:
    """Perform joint fit to COM and Stretch displacement rates (``load_displacement_rates``, read from the runs).

    Parameters:
        f_node_range: Frequency range (Hz) in which to extract mode nodes.

    Returns:
        DisplacementFitResult containing fitted parameters, errors, and node locations.
    """
    df = load_displacement_rates()

    f_com_mhz = df["COM_freq_MHz"].values.astype(float)
    f_com_hz = f_com_mhz * 1e6

    com_rate = df["COM_rate_s-1"].values.astype(float)
    com_err = df["COM_err_s-1"].values.astype(float)

    # Column name compatibility: Stretch_rate_s-1 or Str_rate_s-1
    str_col = "Stretch_rate_s-1" if "Stretch_rate_s-1" in df.columns else "Str_rate_s-1"
    str_err_col = "Stretch_err_s-1" if "Stretch_err_s-1" in df.columns else "Str_err_s-1"

    str_rate = df[str_col].values.astype(float)
    str_err = df[str_err_col].values.astype(float)

    nan = np.full(len(f_com_hz), np.nan)
    com_upper = df["COM_upper_s-1"].values.astype(float) if "COM_upper_s-1" in df.columns else nan
    str_upper = df["Stretch_upper_s-1"].values.astype(float) if "Stretch_upper_s-1" in df.columns else nan

    # Upper limits carry no error bar and are left out of the least-squares fit.
    y_stacked = np.concatenate([com_rate, str_rate])
    err_stacked = np.concatenate([com_err, str_err])
    fitted = np.isfinite(err_stacked)

    def joint_model(f_c, A, lambda_eff):
        com_pred = com_displacement_rate(f_c, A, lambda_eff)
        str_pred = stretch_displacement_rate(f_c, A, lambda_eff)
        return np.concatenate([com_pred, str_pred])[fitted]

    p0 = [2.0e5, LAMBDA_NOM]
    popt, pcov = curve_fit(
        joint_model,
        f_com_hz,
        y_stacked[fitted],
        p0=p0,
        sigma=err_stacked[fitted],
        absolute_sigma=True,
    )
    perr = np.sqrt(np.diagonal(pcov))

    A_fit, lambda_fit = float(popt[0]), float(popt[1])
    A_err, lambda_err = float(perr[0]), float(perr[1])

    lambda_ratio = lambda_fit / LAMBDA_NOM
    lambda_ratio_err = lambda_err / LAMBDA_NOM

    com_nodes_hz, str_nodes_hz = find_nodes(lambda_fit, f_node_range[0], f_node_range[1])
    com_nodes_mhz = [f / 1e6 for f in com_nodes_hz]
    str_nodes_mhz = [f / 1e6 for f in str_nodes_hz]

    return DisplacementFitResult(
        A=A_fit,
        A_err=A_err,
        lambda_eff=lambda_fit,
        lambda_eff_err=lambda_err,
        lambda_nom=LAMBDA_NOM,
        lambda_ratio=lambda_ratio,
        lambda_ratio_err=lambda_ratio_err,
        f_com_mhz=f_com_mhz,
        com_rate=com_rate,
        com_err=com_err,
        str_rate=str_rate,
        str_err=str_err,
        com_nodes_mhz=com_nodes_mhz,
        str_nodes_mhz=str_nodes_mhz,
        com_upper=com_upper,
        str_upper=str_upper,
    )


def save_displacement_results(
    res: DisplacementFitResult,
    output_path: Optional[Path] = None,
) -> Path:
    """Save displacement fit metrics to JSON."""
    dest = output_path or (RESULTS_DIR / "two_ion_displacement_results.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as f:
        json.dump(res.to_dict(), f, indent=2)
    return dest
