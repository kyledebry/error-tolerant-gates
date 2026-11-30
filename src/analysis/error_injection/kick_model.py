"""Expected raw, corrected and error-detected Bell fidelity vs mid-gate kick, from calibration RIDs.

Error model. The tickle displaces the COM mode by alpha (phase chi uniformly random per shot)
while the gate's spin-dependent force F = J_z1 + J_z2 acts on it. The cross term of the two
displacements adds a phase linear in M = m1 + m2, exp(-i phi M), with phi = phi_max sin(chi)
and phi_max proportional to |alpha|, i.e. to the kick duration. It commutes with the gate's
M^2 phase, so after decoding it is a common rotation by phi of both spin-5/2 qudits about an
equatorial axis, acting on (|5/2, 5/2> + |-5/2, -5/2>)/sqrt(2). Averaging the exact rotation
over chi gives
  C(phi_max)  probability that both ions are in the code {+-5/2}
  S(phi_max)  probability that both are in the code or E1 {+-3/2} but not both in the code
              (the sector SWAP_INNER + the +-1/2 recovery addresses)
  F_code(phi_max)  conditional fidelity on the code space: large kicks have 5th-order matrix
              elements connecting +-5/2 that induce unheralded logical errors at O(phi^10),
              (cos^20(phi/2) + 0.5 sin^20(phi/2)) / (cos^10(phi/2) + sin^10(phi/2))^2.

Branch model as in ``model_common``, with background erasure bg:
  E          = 1 - (1 - bg) C
  raw        = (1 - E) F_h F_code + E F_e
  corrected  = H F_hr + R F_r + (1 - H - R) F_e,  H = h (1 - bg) C,  R = eta (1 - bg) S
  detected   = F_h F_code

Calibration:
  F_h        0-kick error-detected gate fidelity from the main text figure MLE
             (RIDs 112971, 112965, 112968; ~99.8%)
  Comparison runs (kick 0 and t_cal = 12.5 us, recovery off/on, erasure detection off/on):
    bg, F_hr kick 0: erasure without recovery; detected fidelity with recovery
    phi_cal  kick t_cal: erasure without recovery = 1 - (1 - bg) C(phi_cal)
    F_e      kick t_cal: raw fidelity without recovery, F_raw = (1 - e_cal) F_h F_code + e_cal F_e
    h, eta   accepted fraction with recovery at kick 0 and t_cal
    F_r      kick t_cal: detected fidelity with recovery = (H F_hr + R F_r) / (H + R)
phi_max(t) = phi_cal t / t_cal. Bands: parametric bootstrap of every calibration run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from src.data.disk_cache import disk_cached
from src.analysis.benchmarking.bell_state_fidelity import (
    extract_direct_counts,
    _direct_params,
    _direct_starts,
    _fit_direct,
    _simulate_direct,
)
from src.analysis.error_injection.kick_sweep import FIGURE_ID, kick_point, kick_settings, kick_time_us
from src.analysis.error_injection.model_common import BAND, N_BOOT, resample
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

CALIBRATION_RIDS = (113530, 113531, 113532, 113533, 113539, 113540, 113541, 113542,
                    113548, 113549, 113550, 113551)
MAIN_POP_RID = 112971
MAIN_PARITY_RIDS = (112965, 112968)
SEED = 113530
TREATMENTS = ("raw", "corrected", "detected")
SPIN = 2.5
# Uniform kick phase chi: phi_max sin(chi) sampled on chi in (0, pi/2) (sector probabilities are even in phi).
_SIN_CHI = np.sin((np.arange(256) + 0.5) * np.pi / 512)

_M = np.arange(SPIN, -SPIN - 1, -1)
_JY = np.diag(np.sqrt(SPIN * (SPIN + 1) - _M[1:] * (_M[1:] + 1)), 1) / 2j
_JY = _JY + _JY.conj().T
_JY_EIG, _JY_VEC = np.linalg.eigh(_JY)
_CODE = np.isin(_M, [SPIN, -SPIN])
_RECOVERABLE = _CODE | np.isin(_M, [SPIN - 1, 1 - SPIN])


def rotation_sectors(phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(C, S) of the decoded Bell state after a common rotation by phi (rad) about J_y."""
    phi = np.asarray(phi, dtype=float)
    phase = np.exp(-1j * phi[..., None] * _JY_EIG)
    # Columns of d(phi) = exp(-i phi J_y) for m = +5/2 and m = -5/2.
    top, bottom = ((phase * _JY_VEC[col].conj()) @ _JY_VEC.T for col in (0, -1))
    amp = (top[..., :, None] * top[..., None, :] + bottom[..., :, None] * bottom[..., None, :]) / np.sqrt(2)
    p = np.abs(amp) ** 2
    code = p[..., _CODE, :][..., _CODE].sum(axis=(-2, -1))
    recoverable = p[..., _RECOVERABLE, :][..., _RECOVERABLE].sum(axis=(-2, -1))
    return code, recoverable - code


def kick_sectors(phi_max: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(C, S) averaged over the uniform kick phase, phi = phi_max sin(chi)."""
    code, rescue = rotation_sectors(np.asarray(phi_max, dtype=float)[..., None] * _SIN_CHI)
    return code.mean(axis=-1), rescue.mean(axis=-1)


def rotation_code_fidelity(phi: np.ndarray) -> np.ndarray:
    """Conditional fidelity on the code space after a rotation by phi about an equatorial axis."""
    phi = np.asarray(phi, dtype=float)
    c = np.cos(phi / 2) ** 5
    s = np.sin(phi / 2) ** 5
    return (c ** 4 + 0.5 * s ** 4) / (c ** 2 + s ** 2) ** 2


def kick_code_fidelity(phi_max: np.ndarray) -> np.ndarray:
    """Code-space conditional fidelity averaged over the uniform kick phase, phi = phi_max sin(chi)."""
    fid = rotation_code_fidelity(np.asarray(phi_max, dtype=float)[..., None] * _SIN_CHI)
    return fid.mean(axis=-1)


def calibration_points(runs: Sequence[NDScanRun]) -> Tuple[float, Dict[Tuple[float, bool, int], dict]]:
    """Calibration kick duration (us) and pooled points at kick 0 and t_cal for every treatment."""
    kicks = np.unique(np.concatenate([kick_time_us(r) for r in runs]))
    if len(kicks) != 2 or kicks[0] != 0:
        raise ValueError(f"Calibration runs must use kick 0 and one kick duration, got {kicks}")
    t_cal = float(kicks[1])
    points = {(t, det, rec): kick_point(runs, t, det, rec) for t in kicks for det in (False, True) for rec in (0, 1)}
    return t_cal, points


def calibrate(runs: Sequence[NDScanRun], f_h: float) -> Dict[str, float]:
    """Model inputs from the calibration runs and main-figure 0-kick fidelity."""
    t_cal, pt = calibration_points(runs)
    c = {"t_cal_us": t_cal, "bg": pt[(0.0, True, 0)]["erasure"], "F_hr": pt[(0.0, True, 1)]["fidelity"]}
    e_cal = pt[(t_cal, True, 0)]["erasure"]
    c["phi_cal"] = brentq(lambda x: 1 - (1 - c["bg"]) * kick_sectors(x)[0] - e_cal, 0.0, np.pi / 2)
    c["F_h"] = f_h
    fc_cal = float(kick_code_fidelity(c["phi_cal"]))
    c["F_e"] = (pt[(t_cal, False, 0)]["fidelity"] - (1 - e_cal) * c["F_h"] * fc_cal) / e_cal
    code, rescue = (float(v) for v in kick_sectors(c["phi_cal"]))
    c["h"] = (1 - pt[(0.0, True, 1)]["erasure"]) / (1 - c["bg"])
    c["eta"] = ((1 - pt[(t_cal, True, 1)]["erasure"]) / (1 - c["bg"]) - c["h"] * code) / rescue
    H, R = c["h"] * (1 - c["bg"]) * code, c["eta"] * (1 - c["bg"]) * rescue
    c["F_r"] = (pt[(t_cal, True, 1)]["fidelity"] * (H + R) - H * c["F_hr"]) / R
    return c


def expected_fidelity(kick_us: np.ndarray, c: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Raw, corrected and detected fidelity at kick duration (us)."""
    phi_max = c["phi_cal"] * np.asarray(kick_us, dtype=float) / c["t_cal_us"]
    code, rescue = kick_sectors(phi_max)
    f_code = kick_code_fidelity(phi_max)
    E = 1 - (1 - c["bg"]) * code
    H, R = c["h"] * (1 - c["bg"]) * code, c["eta"] * (1 - c["bg"]) * rescue
    raw = (1 - E) * c["F_h"] * f_code + E * c["F_e"]
    corrected = H * c["F_hr"] + R * c["F_r"] + (1 - H - R) * c["F_e"]
    detected = c["F_h"] * f_code
    return {k: np.clip(v, 0.0, 1.0) for k, v in zip(TREATMENTS, (raw, corrected, detected))}


from src.analysis.error_injection.breakeven import crossover_summary


@dataclass
class KickModelResult:
    """Calibrated model parameters and expected fidelity curves with bootstrap bands."""

    calibration: Dict[str, float]
    calibration_err: Dict[str, float]
    kick_time_us: np.ndarray
    expected: Dict[str, np.ndarray]
    lower: Dict[str, np.ndarray]
    upper: Dict[str, np.ndarray]
    n_boot: int = N_BOOT

    breakeven: Optional[dict] = None


@disk_cached()
def analyze_kick_model(kick_us: np.ndarray, scan_runs: Sequence[NDScanRun] = (),
                       figure_id: Optional[str] = FIGURE_ID, n_boot: int = N_BOOT,
                       seed: int = SEED) -> KickModelResult:
    """Calibrate on CALIBRATION_RIDS, MAIN_POP_RID and MAIN_PARITY_RIDS and bootstrap the expected curves on `kick_us`.

    ``scan_runs`` are only checked to share the calibration runs' kick settings.
    """
    runs = [load_experiment(rid, figure_id=figure_id) for rid in CALIBRATION_RIDS]
    kick_settings(list(runs) + list(scan_runs))
    pop_run = load_experiment(MAIN_POP_RID, figure_id=figure_id)
    parity_runs = [load_experiment(rid, figure_id=figure_id) for rid in MAIN_PARITY_RIDS]
    kick_us = np.asarray(kick_us, dtype=float)

    d_main = extract_direct_counts(pop_run, parity_runs)
    u_hat, _ = _fit_direct(d_main, _direct_starts(d_main))
    p_hat = _direct_params(u_hat)
    f_h_main = 0.5 * float(p_hat[:3].sum())

    cal = calibrate(runs, f_h=f_h_main)
    expected = expected_fidelity(kick_us, cal)

    rng = np.random.default_rng(seed)
    boot_cal: List[Dict[str, float]] = []
    boot_curves = {k: [] for k in TREATMENTS}
    for _ in range(n_boot):
        db = _simulate_direct(p_hat, d_main, rng)
        ub, _ = _fit_direct(db, [u_hat, _direct_starts(db)[0]])
        f_h_b = 0.5 * float(_direct_params(ub)[:3].sum())
        b = calibrate([resample(run, rng) for run in runs], f_h=f_h_b)
        boot_cal.append(b)
        for k, v in expected_fidelity(kick_us, b).items():
            boot_curves[k].append(v)
    lower, upper = {}, {}
    for k in TREATMENTS:
        lower[k], upper[k] = np.percentile(np.asarray(boot_curves[k]), BAND, axis=0)
    cal_err = {k: float(np.std([b[k] for b in boot_cal], ddof=1)) for k in cal}
    result = KickModelResult(cal, cal_err, kick_us, expected, lower, upper, n_boot)
    result.breakeven = crossover_summary(kick_us, expected, boot_curves)
    return result
