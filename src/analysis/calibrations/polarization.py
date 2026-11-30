"""Polarization ratio analysis from Delta-m = 2 and Delta-m = 1 Raman transitions.

Extracts the ratio of vertically-polarized light (pi) to horizontally-polarized light
(sigma+ / sigma-) from the measured two-photon Raman Rabi frequencies on 40Ca+
prepared in D_5/2, m = -5/2, mediated by the P_3/2 intermediate manifold.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Optional
import numpy as np
from scipy.optimize import curve_fit

from src.data.ndscan_parser import NDScanRun


def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, j3: float, m3: float) -> float:
    """Compute Clebsch-Gordan coefficient <j1, m1; j2, m2 | j3, m3> via Racah formula."""
    if not np.isclose(m1 + m2, m3):
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if not (abs(j1 - j2) <= j3 <= j1 + j2):
        return 0.0

    # Ensure integer indices for factorials
    j1_i, m1_i = int(round(2 * j1)), int(round(2 * m1))
    j2_i, m2_i = int(round(2 * j2)), int(round(2 * m2))
    j3_i, m3_i = int(round(2 * j3)), int(round(2 * m3))

    f = math.factorial

    # Prefactor
    num_f = (
        (j3_i + 1)
        * f((j3_i + j1_i - j2_i) // 2)
        * f((j3_i - j1_i + j2_i) // 2)
        * f((j1_i + j2_i - j3_i) // 2)
    )
    den_f = f((j1_i + j2_i + j3_i + 2) // 2)
    prefactor = math.sqrt(num_f / den_f)

    prefactor *= math.sqrt(
        f((j3_i + m3_i) // 2)
        * f((j3_i - m3_i) // 2)
        * f((j1_i - m1_i) // 2)
        * f((j1_i + m1_i) // 2)
        * f((j2_i - m2_i) // 2)
        * f((j2_i + m2_i) // 2)
    )

    k_min = max(
        0,
        (j2_i - j3_i - m1_i) // 2,
        (j1_i - j3_i + m2_i) // 2,
    )
    k_max = min(
        (j1_i + j2_i - j3_i) // 2,
        (j1_i - m1_i) // 2,
        (j2_i + m2_i) // 2,
    )

    s = 0.0
    for k in range(k_min, k_max + 1):
        num = (-1) ** k
        den = (
            f(k)
            * f((j1_i + j2_i - j3_i) // 2 - k)
            * f((j1_i - m1_i) // 2 - k)
            * f((j2_i + m2_i) // 2 - k)
            * f((j3_i - j2_i + m1_i) // 2 + k)
            * f((j3_i - j1_i - m2_i) // 2 + k)
        )
        s += num / den

    return prefactor * s


def compute_clebsch_gordan_factors() -> Dict[str, float]:
    """Compute all transition Clebsch-Gordan coefficients for D5/2 -> P3/2 -> D5/2 Raman ladder.

    Initial state: |D5/2, m = -5/2>
    Intermediate manifold: P3/2 (J = 3/2)
    Final states:
      - Delta-m = 2: |D5/2, m = -1/2>
      - Delta-m = 1: |D5/2, m = -3/2>

    Returns:
        Dictionary of individual and product Clebsch-Gordan coefficients.
    """
    # Absorption from |5/2, -5/2>:
    # Only q = +1 (sigma+) can reach P3/2 (m_i = -3/2)
    cg_abs_m52_q1 = clebsch_gordan(2.5, -2.5, 1.0, 1.0, 1.5, -1.5)  # sqrt(2/3)

    # Delta-m = 2: Emission of q = -1 (sigma-) to |5/2, -1/2>
    cg_emit_m12_qm1 = clebsch_gordan(2.5, -0.5, 1.0, -1.0, 1.5, -1.5)  # sqrt(1/15)
    cg_prod_m2 = cg_abs_m52_q1 * cg_emit_m12_qm1  # sqrt(2/45)

    # Delta-m = 1, Pathway 1: Emission of q = 0 (pi) from m_i = -3/2 to |5/2, -3/2>
    cg_emit_m32_q0 = clebsch_gordan(2.5, -1.5, 1.0, 0.0, 1.5, -1.5)  # -sqrt(4/15)
    cg_prod_m1_path1 = cg_abs_m52_q1 * cg_emit_m32_q0  # -sqrt(8/45) = -2*sqrt(2/45)

    # Delta-m = 1, Pathway 2: Absorption of q = 0 (pi) from |5/2, -5/2> to P3/2, m_i = -5/2
    # m_i = -5/2 does not exist in J = 3/2, so CG is 0
    cg_abs_m52_q0 = clebsch_gordan(2.5, -2.5, 1.0, 0.0, 1.5, -2.5)  # 0.0
    cg_prod_m1_path2 = 0.0

    return {
        "cg_abs_m52_q1": cg_abs_m52_q1,
        "cg_emit_m12_qm1": cg_emit_m12_qm1,
        "cg_prod_m2": cg_prod_m2,
        "cg_emit_m32_q0": cg_emit_m32_q0,
        "cg_prod_m1_path1": cg_prod_m1_path1,
        "cg_abs_m52_q0": cg_abs_m52_q0,
        "cg_prod_m1_path2": cg_prod_m1_path2,
        "cg_ratio_path1_to_m2": abs(cg_prod_m1_path1 / cg_prod_m2),
    }


@dataclass
class RabiFitResult:
    """Results from fitting a Rabi flop dataset."""

    rid: int
    delta_m: int
    t_data: np.ndarray
    p_data: np.ndarray
    err_data: np.ndarray
    y0: float
    y0_err: float
    amplitude: float
    amplitude_err: float
    frequency_hz: float
    frequency_hz_err: float
    omega_rad_s: float
    omega_rad_s_err: float
    chi2: float
    dof: int
    reduced_chi2: float
    damped: bool = False
    gamma: float = 0.0
    gamma_err: float = 0.0

    def eval(self, t: np.ndarray) -> np.ndarray:
        """Evaluate fit curve clamped to [0, 1]."""
        val = self.y0 + self.amplitude * np.cos(2.0 * np.pi * self.frequency_hz * t)
        return np.clip(val, 0.0, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rid": self.rid,
            "delta_m": self.delta_m,
            "y0": self.y0,
            "y0_err": self.y0_err,
            "amplitude": self.amplitude,
            "amplitude_err": self.amplitude_err,
            "frequency_hz": self.frequency_hz,
            "frequency_hz_err": self.frequency_hz_err,
            "frequency_khz": self.frequency_hz / 1e3,
            "frequency_khz_err": self.frequency_hz_err / 1e3,
            "omega_rad_s": self.omega_rad_s,
            "omega_rad_s_err": self.omega_rad_s_err,
            "chi2": self.chi2,
            "dof": self.dof,
            "reduced_chi2": self.reduced_chi2,
            "damped": self.damped,
            "gamma": self.gamma,
            "gamma_err": self.gamma_err,
        }


@dataclass
class SpectrumFitResult:
    """Results from fitting a detuning spectrum with sinc^2 resonance dip."""

    rid: int
    delta_m: int
    det_hz: np.ndarray
    p_data: np.ndarray
    err_data: np.ndarray
    y0: float
    y0_err: float
    depth: float
    depth_err: float
    f0_hz: float
    f0_hz_err: float
    width_hz: float
    width_hz_err: float
    chi2: float
    dof: int
    reduced_chi2: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rid": self.rid,
            "delta_m": self.delta_m,
            "f0_mhz": self.f0_hz / 1e6,
            "f0_mhz_err": self.f0_hz_err / 1e6,
            "width_khz": self.width_hz / 1e3,
            "width_khz_err": self.width_hz_err / 1e3,
            "depth": self.depth,
            "depth_err": self.depth_err,
            "y0": self.y0,
            "y0_err": self.y0_err,
            "chi2": self.chi2,
            "dof": self.dof,
            "reduced_chi2": self.reduced_chi2,
        }


@dataclass
class PolarizationRatioResult:
    """Consolidated polarization ratio results from Rabi frequency measurements."""

    omega_m2: float
    omega_m2_err: float
    omega_m1: float
    omega_m1_err: float
    rabi_ratio: float
    rabi_ratio_err: float

    # Model A: Rigorous quantum selection rule (Pathway 1 active, Pathway 2 forbidden)
    # Omega_2 / Omega_1 = (1 / sqrt(8)) * (E_H / E_V)
    # P_V / P_H = 1 / [8 * (Omega_2 / Omega_1)^2]
    power_ratio_single_pathway: float
    power_ratio_single_pathway_err: float
    inv_power_ratio_single_pathway: float
    inv_power_ratio_single_pathway_err: float
    suppression_db_single_pathway: float
    suppression_db_single_pathway_err: float

    # Model B: Equal constructive amplitude two-pathway assumption (2x Omega_1)
    # P_V / P_H = 1 / [32 * (Omega_2 / Omega_1)^2]
    power_ratio_two_pathways: float
    power_ratio_two_pathways_err: float
    inv_power_ratio_two_pathways: float
    inv_power_ratio_two_pathways_err: float
    suppression_db_two_pathways: float

    # Model C: Two pathways adding in intensity (2x P_1)
    # P_V / P_H = 1 / [16 * (Omega_2 / Omega_1)^2]
    power_ratio_intensity_sum: float
    power_ratio_intensity_sum_err: float
    inv_power_ratio_intensity_sum: float
    inv_power_ratio_intensity_sum_err: float
    suppression_db_intensity_sum: float

    cg_factors: Dict[str, float] = field(default_factory=compute_clebsch_gordan_factors)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "omega_delta_m2_khz": self.omega_m2 / (2.0 * np.pi * 1e3),
            "omega_delta_m2_khz_err": self.omega_m2_err / (2.0 * np.pi * 1e3),
            "omega_delta_m1_khz": self.omega_m1 / (2.0 * np.pi * 1e3),
            "omega_delta_m1_khz_err": self.omega_m1_err / (2.0 * np.pi * 1e3),
            "rabi_frequency_ratio_m2_over_m1": self.rabi_ratio,
            "rabi_frequency_ratio_m2_over_m1_err": self.rabi_ratio_err,
            "rabi_frequency_ratio_m1_over_m2": 1.0 / self.rabi_ratio,
            "rabi_frequency_ratio_m1_over_m2_err": self.rabi_ratio_err / (self.rabi_ratio**2),
            "clebsch_gordan_factors": self.cg_factors,
            "single_active_pathway_model": {
                "description": (
                    "Rigorous dipole selection rule on P3/2 intermediate manifold: "
                    "Only Pathway 1 (sigma+ from H on Beam 1, pi from V on Beam 2) has non-zero amplitude. "
                    "Pathway 2 (pi from V on Beam 1, sigma- from H on Beam 2) couples to m_i = -5/2, "
                    "which does not exist in P3/2 (J=3/2), so CG = 0."
                ),
                "power_ratio_P_V_over_P_H": self.power_ratio_single_pathway,
                "power_ratio_P_V_over_P_H_err": self.power_ratio_single_pathway_err,
                "power_ratio_P_V_over_P_H_ppm": self.power_ratio_single_pathway * 1e6,
                "power_ratio_P_V_over_P_H_ppm_err": self.power_ratio_single_pathway_err * 1e6,
                "power_ratio_P_H_over_P_V": self.inv_power_ratio_single_pathway,
                "power_ratio_P_H_over_P_V_err": self.inv_power_ratio_single_pathway_err,
                "suppression_db": self.suppression_db_single_pathway,
                "suppression_db_err": self.suppression_db_single_pathway_err,
            },
            "two_pathway_constructive_model": {
                "description": "Constructive addition of two pathways with equal amplitude (2x Omega_1).",
                "power_ratio_P_V_over_P_H": self.power_ratio_two_pathways,
                "power_ratio_P_V_over_P_H_err": self.power_ratio_two_pathways_err,
                "power_ratio_P_V_over_P_H_ppm": self.power_ratio_two_pathways * 1e6,
                "power_ratio_P_H_over_P_V": self.inv_power_ratio_two_pathways,
                "power_ratio_P_H_over_P_V_err": self.inv_power_ratio_two_pathways_err,
                "suppression_db": self.suppression_db_two_pathways,
            },
            "two_pathway_intensity_sum_model": {
                "description": "Incoherent addition of two pathways in intensity (2x P_1).",
                "power_ratio_P_V_over_P_H": self.power_ratio_intensity_sum,
                "power_ratio_P_V_over_P_H_err": self.power_ratio_intensity_sum_err,
                "power_ratio_P_V_over_P_H_ppm": self.power_ratio_intensity_sum * 1e6,
                "power_ratio_P_H_over_P_V": self.inv_power_ratio_intensity_sum,
                "power_ratio_P_H_over_P_V_err": self.inv_power_ratio_intensity_sum_err,
                "suppression_db": self.suppression_db_intensity_sum,
            },
        }


@dataclass
class PolarizationAnalysisResult:
    """Full container for both spectra, both Rabi flops, and extracted polarization ratios."""

    spec_m2: SpectrumFitResult
    rabi_m2: RabiFitResult
    spec_m1: SpectrumFitResult
    rabi_m1: RabiFitResult
    ratio: PolarizationRatioResult

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spectrum_delta_m2": self.spec_m2.to_dict(),
            "rabi_delta_m2": self.rabi_m2.to_dict(),
            "spectrum_delta_m1": self.spec_m1.to_dict(),
            "rabi_delta_m1": self.rabi_m1.to_dict(),
            "polarization_ratio": self.ratio.to_dict(),
        }


def fit_rabi_flop(
    t_s: np.ndarray,
    p_avg: np.ndarray,
    p_err: Optional[np.ndarray] = None,
    rid: int = 0,
    delta_m: int = 2,
) -> RabiFitResult:
    """Fit Rabi flopping oscillation P_avg(t) = y0 + A * cos(2*pi*f*t)."""
    t_arr = np.asarray(t_s, dtype=float)
    y_arr = np.asarray(p_avg, dtype=float)

    if p_err is not None:
        err_arr = np.asarray(p_err, dtype=float)
        err_arr = np.where(err_arr > 0, err_arr, np.full_like(err_arr, 0.02))
    else:
        err_arr = np.full_like(y_arr, 0.02)

    # Initial frequency guess from peak or zero-crossing
    # For delta-m=2: period ~8.5 us -> ~120 kHz
    # For delta-m=1: period ~220 us -> ~4.6 kHz
    if delta_m == 2:
        f_guess = 120e3
    else:
        f_guess = 4.6e3

    p0 = [0.5, 0.5, f_guess]
    bounds = ([0.0, 0.0, 100.0], [1.0, 1.0, 1e6])

    def model(t, y0, a, f):
        return y0 + a * np.cos(2.0 * np.pi * f * t)

    popt, pcov = curve_fit(
        model,
        t_arr,
        y_arr,
        sigma=err_arr,
        p0=p0,
        bounds=bounds,
        absolute_sigma=True,
    )
    perr = np.sqrt(np.diag(pcov))

    y0, a, f = popt[0], popt[1], popt[2]
    y0_err, a_err, f_err = perr[0], perr[1], perr[2]

    residuals = (y_arr - model(t_arr, *popt)) / err_arr
    chi2 = float(np.sum(residuals**2))
    dof = len(t_arr) - len(popt)
    red_chi2 = chi2 / dof if dof > 0 else 0.0

    omega = 2.0 * np.pi * f
    omega_err = 2.0 * np.pi * f_err

    return RabiFitResult(
        rid=rid,
        delta_m=delta_m,
        t_data=t_arr,
        p_data=y_arr,
        err_data=err_arr,
        y0=y0,
        y0_err=y0_err,
        amplitude=a,
        amplitude_err=a_err,
        frequency_hz=f,
        frequency_hz_err=f_err,
        omega_rad_s=omega,
        omega_rad_s_err=omega_err,
        chi2=chi2,
        dof=dof,
        reduced_chi2=red_chi2,
    )


def fit_spectrum_sinc2(
    det_hz: np.ndarray,
    p_avg: np.ndarray,
    p_err: Optional[np.ndarray] = None,
    rid: int = 0,
    delta_m: int = 2,
) -> SpectrumFitResult:
    """Fit detuning spectrum to sinc^2 resonance dip P(f) = y0 - depth * sinc^2((f - f0)/w)."""
    f_arr = np.asarray(det_hz, dtype=float)
    y_arr = np.asarray(p_avg, dtype=float)

    if p_err is not None:
        err_arr = np.asarray(p_err, dtype=float)
        err_arr = np.where(err_arr > 0, err_arr, np.full_like(err_arr, 0.02))
    else:
        err_arr = np.full_like(y_arr, 0.02)

    min_idx = np.argmin(y_arr)
    f0_guess = float(f_arr[min_idx])
    w_guess = 250e3 if delta_m == 2 else 10e3

    p0 = [1.0, 0.95, f0_guess, w_guess]
    bounds = (
        [0.5, 0.1, f_arr.min(), 1e2],
        [1.05, 1.05, f_arr.max(), 2e6],
    )

    def model(f, y0, depth, f0, w):
        u = (f - f0) / w
        return y0 - depth * (np.sinc(u)) ** 2

    popt, pcov = curve_fit(
        model,
        f_arr,
        y_arr,
        sigma=err_arr,
        p0=p0,
        bounds=bounds,
        absolute_sigma=True,
    )
    perr = np.sqrt(np.diag(pcov))

    residuals = (y_arr - model(f_arr, *popt)) / err_arr
    chi2 = float(np.sum(residuals**2))
    dof = len(f_arr) - len(popt)
    red_chi2 = chi2 / dof if dof > 0 else 0.0

    return SpectrumFitResult(
        rid=rid,
        delta_m=delta_m,
        det_hz=f_arr,
        p_data=y_arr,
        err_data=err_arr,
        y0=popt[0],
        y0_err=perr[0],
        depth=popt[1],
        depth_err=perr[1],
        f0_hz=popt[2],
        f0_hz_err=perr[2],
        width_hz=popt[3],
        width_hz_err=perr[3],
        chi2=chi2,
        dof=dof,
        reduced_chi2=red_chi2,
    )


def calculate_polarization_ratio(
    omega_m2: float,
    omega_m2_err: float,
    omega_m1: float,
    omega_m1_err: float,
) -> PolarizationRatioResult:
    """Calculate the ratio of horizontal to vertical light power from Rabi frequencies.

    Clebsch-Gordan factors:
      - Delta-m = 2:
        Absorption <5/2, -5/2; 1, 1 | 3/2, -3/2> = sqrt(2/3)
        Emission   <5/2, -1/2; 1, -1 | 3/2, -3/2> = sqrt(1/15)
        Product = sqrt(2/45)
        Electric field product: E_{1, sigma+} * E_{2, sigma-} = (E_H / sqrt(2)) * (E_H / sqrt(2)) = (1/2) * E_H^2
        Omega_2 = K * sqrt(2/45) * (1/2) * E_H^2

      - Delta-m = 1:
        Pathway 1: sigma+ from Beam 1 (H), pi from Beam 2 (V)
          Absorption <5/2, -5/2; 1, 1 | 3/2, -3/2> = sqrt(2/3)
          Emission   <5/2, -3/2; 1, 0 | 3/2, -3/2> = -sqrt(4/15)
          Product = -sqrt(8/45) = -2 * sqrt(2/45)
          Electric field product: (E_H / sqrt(2)) * E_V
          Omega_1^(1) = K * [2 * sqrt(2/45)] * (1 / sqrt(2)) * E_H * E_V = K * sqrt(2/45) * sqrt(2) * E_H * E_V
        Pathway 2: pi from Beam 1 (V), sigma- from Beam 2 (H)
          Intermediate state would be |3/2, -5/2>, which does not exist in P3/2 (J=3/2).
          Clebsch-Gordan coefficient = 0.
          Omega_1^(2) = 0.

      - Ratio Omega_2 / Omega_1:
        Under rigorous single active pathway:
          Omega_2 / Omega_1 = [(1/2) * E_H^2] / [sqrt(2) * E_H * E_V] = (1 / sqrt(8)) * (E_H / E_V)
          E_V / E_H = (1 / sqrt(8)) / (Omega_2 / Omega_1)
          P_V / P_H = (E_V / E_H)^2 = 1 / [8 * (Omega_2 / Omega_1)^2]
          P_H / P_V = 8 * (Omega_2 / Omega_1)^2

        Under equal constructive two-pathway assumption (amplitude x 2):
          Omega_1_tot = 2 * Omega_1^(1)
          Omega_2 / Omega_1 = (1 / sqrt(32)) * (E_H / E_V)
          P_V / P_H = 1 / [32 * (Omega_2 / Omega_1)^2]
          P_H / P_V = 32 * (Omega_2 / Omega_1)^2

        Under two-pathway intensity addition (power x 2):
          P_V / P_H = 1 / [16 * (Omega_2 / Omega_1)^2]
          P_H / P_V = 16 * (Omega_2 / Omega_1)^2
    """
    r = omega_m2 / omega_m1
    r_err = r * math.sqrt((omega_m2_err / omega_m2) ** 2 + (omega_m1_err / omega_m1) ** 2)

    # Model A: Single active pathway
    pv_ph_single = 1.0 / (8.0 * r**2)
    pv_ph_single_err = 2.0 * pv_ph_single * (r_err / r)
    ph_pv_single = 1.0 / pv_ph_single
    ph_pv_single_err = 2.0 * ph_pv_single * (r_err / r)
    db_single = 10.0 * math.log10(pv_ph_single)
    db_single_err = (10.0 / math.log(10.0)) * (pv_ph_single_err / pv_ph_single)

    # Model B: Two equal constructive pathways (2x amplitude)
    pv_ph_two = 1.0 / (32.0 * r**2)
    pv_ph_two_err = 2.0 * pv_ph_two * (r_err / r)
    ph_pv_two = 1.0 / pv_ph_two
    ph_pv_two_err = 2.0 * ph_pv_two * (r_err / r)
    db_two = 10.0 * math.log10(pv_ph_two)

    # Model C: Two pathways adding in intensity (2x power)
    pv_ph_int = 1.0 / (16.0 * r**2)
    pv_ph_int_err = 2.0 * pv_ph_int * (r_err / r)
    ph_pv_int = 1.0 / pv_ph_int
    ph_pv_int_err = 2.0 * ph_pv_int * (r_err / r)
    db_int = 10.0 * math.log10(pv_ph_int)

    return PolarizationRatioResult(
        omega_m2=omega_m2,
        omega_m2_err=omega_m2_err,
        omega_m1=omega_m1,
        omega_m1_err=omega_m1_err,
        rabi_ratio=r,
        rabi_ratio_err=r_err,
        power_ratio_single_pathway=pv_ph_single,
        power_ratio_single_pathway_err=pv_ph_single_err,
        inv_power_ratio_single_pathway=ph_pv_single,
        inv_power_ratio_single_pathway_err=ph_pv_single_err,
        suppression_db_single_pathway=db_single,
        suppression_db_single_pathway_err=db_single_err,
        power_ratio_two_pathways=pv_ph_two,
        power_ratio_two_pathways_err=pv_ph_two_err,
        inv_power_ratio_two_pathways=ph_pv_two,
        inv_power_ratio_two_pathways_err=ph_pv_two_err,
        suppression_db_two_pathways=db_two,
        power_ratio_intensity_sum=pv_ph_int,
        power_ratio_intensity_sum_err=pv_ph_int_err,
        inv_power_ratio_intensity_sum=ph_pv_int,
        inv_power_ratio_intensity_sum_err=ph_pv_int_err,
        suppression_db_intensity_sum=db_int,
    )


def analyze_polarization_experiments(
    run_spec_m2: NDScanRun,
    run_rabi_m2: NDScanRun,
    run_spec_m1: NDScanRun,
    run_rabi_m1: NDScanRun,
) -> PolarizationAnalysisResult:
    """Perform full polarization analysis across the 4 runs."""
    # 1. Delta-m = 2 spectrum
    det_m2 = run_spec_m2.axes.get("motional_cat.MotionalCatState.detuning", run_spec_m2.axes.get("axis_0"))
    p_spec_m2 = run_spec_m2.channels["P_avg"]
    err_spec_m2 = run_spec_m2.channel_errors.get("P_avg")
    spec_fit_m2 = fit_spectrum_sinc2(det_m2, p_spec_m2, err_spec_m2, rid=run_spec_m2.rid, delta_m=2)

    # 2. Delta-m = 2 Rabi flop
    t_m2 = run_rabi_m2.axes.get("motional_cat.MotionalCatState.pulse_time", run_rabi_m2.axes.get("axis_0"))
    p_rabi_m2 = run_rabi_m2.channels["P_avg"]
    err_rabi_m2 = run_rabi_m2.channel_errors.get("P_avg")
    rabi_fit_m2 = fit_rabi_flop(
        t_m2,
        p_rabi_m2,
        err_rabi_m2,
        rid=run_rabi_m2.rid,
        delta_m=2,
    )

    # 3. Delta-m = 1 spectrum
    det_m1 = run_spec_m1.axes.get("motional_cat.MotionalCatState.detuning", run_spec_m1.axes.get("axis_0"))
    p_spec_m1 = run_spec_m1.channels["P_avg"]
    err_spec_m1 = run_spec_m1.channel_errors.get("P_avg")
    spec_fit_m1 = fit_spectrum_sinc2(det_m1, p_spec_m1, err_spec_m1, rid=run_spec_m1.rid, delta_m=1)

    # 4. Delta-m = 1 Rabi flop
    t_m1 = run_rabi_m1.axes.get("motional_cat.MotionalCatState.pulse_time", run_rabi_m1.axes.get("axis_0"))
    p_rabi_m1 = run_rabi_m1.channels["P_avg"]
    err_rabi_m1 = run_rabi_m1.channel_errors.get("P_avg")
    rabi_fit_m1 = fit_rabi_flop(
        t_m1,
        p_rabi_m1,
        err_rabi_m1,
        rid=run_rabi_m1.rid,
        delta_m=1,
    )

    # 5. Polarization ratio extraction
    ratio_result = calculate_polarization_ratio(
        omega_m2=rabi_fit_m2.omega_rad_s,
        omega_m2_err=rabi_fit_m2.omega_rad_s_err,
        omega_m1=rabi_fit_m1.omega_rad_s,
        omega_m1_err=rabi_fit_m1.omega_rad_s_err,
    )

    return PolarizationAnalysisResult(
        spec_m2=spec_fit_m2,
        rabi_m2=rabi_fit_m2,
        spec_m1=spec_fit_m1,
        rabi_m1=rabi_fit_m1,
        ratio=ratio_result,
    )
