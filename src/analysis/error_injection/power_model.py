"""Expected raw, corrected and detected Bell fidelity vs static beam-1 power error, from calibration RIDs.

Error model. Beam 1 adds a single-ion J_z^2 light shift proportional to its power, so a setpoint
change delta rotates both ions by exp(-i theta J_z^2), theta = pi k delta (k in J_z^2-correction
turns per unit setpoint change; k also holds the geometric pi/2 J_z^2 phase's share). The
spin-dependent force scales as sqrt(P_0 P_1), so the cross phase pi J_z1 J_z2 grows by the same
fraction delta: exp(-i pi eps J_z1 J_z2) with eps = -delta in the convention of theta (for
common red detuning the light shift and the geometric phases have opposite signs; the beam-1
area minus the geometric share gives k = 8.3 vs the measured 8.7 +- 0.2, the same sign 9.3).
Within the code it only changes the pair's phase, so it adds erasures but no detected error.
The natural shot-to-shot power noise of both beams adds a Gaussian spread sigma_0 to theta
(its 0.4% rms spread in eps is neglected). After decoding, the rotated Bell pair gives
  C(theta)  probability that both ions remain in the code {+-5/2}
  X(theta)  probability that an ion is in {+-3/2}, which the +-1/2 recovery (no SWAP) cannot rescue
averaged over theta ~ N(pi k delta, sigma_0^2). Erasures from eps are assumed rescued like those
of J_z^2 (they are 1% of the erasures at the largest delta). Branch model of ``model_common``
with an angle-resolved rescue:
  E          = 1 - (1 - bg) C
  corrected  = H F_hr + R F_r + (1 - H - R) F_e,  H = h (1 - E),  R = eta (E - bg)
  detected   = F_det_0
  eta        = eta_cal r / r_cal,  r = 1 - X / (1 - C) the rescuable share of J_z^2 erasures,
             r_cal its value at the calibration injection
Raw: without erasure detection only m = -5/2 is deshelved (bright), so erased ions read dark and
still contribute to P_0 + P_2 and the fringe. The ideal raw fidelity F_ideal(theta) follows
exactly from the rotated Bell pair, the analysis pulse R(pi/2) exp(-i pi/2 J_z^2) R(pi/2) and
this readout, with the same estimator as the data; raw = F_raw(0) F_ideal(theta) / F_ideal(0)
(the inject-0 raw fidelity sets the contrast). A constant erased-shot fidelity F_e instead
ignores how the erased population moves between {+-1/2} and {+-3/2} with angle.

Calibration (per recovery-calibration epoch, see EPOCHS):
  sigma_0    fractional area noise of both beams (single-ion Rabi decays, RIDs 107226/107228)
             times this gate's beam-0 (gate + compensation) and beam-1 areas
  k          RID 117626: erasure vs static setpoint change with the 300 us per-shot relock
             (with the eps term); x0 free, width sigma_0, background from the same-day J_z^2
             scan RID 117596. Scaled to
             the sweep by the beam-1 area ratio (pulse time + 4 us per loop over the pi time).
  bg         the epoch's J_z^2 scan with the per-shot relock at the sweep settings, width sigma_0
  F_h ... F_r  binary injection theta_cal = 0.25 rad x recovery, the epoch's runs with (detect)
             and without (raw) erasure detection, recovery settings of its sweep blocks:
    F_h      accepted fidelity without recovery (mean of inject 0 and theta_cal)
    F_e      raw fidelity at theta_cal = (1 - E_cal) F_h + E_cal F_e (unrescued shots, corrected)
    F_raw(0) raw fidelity at inject 0
    h, eta   accepted fraction with recovery = h (1 - E) + eta (E - bg) at inject 0 and theta_cal
    F_hr     accepted fidelity with recovery at inject 0
    F_r      accepted fidelity with recovery at theta_cal = (H F_hr + R F_r) / (H + R)
  Fidelities (P_0 + P_2 + A)/2 as in ``qec_runs``, A capped at 1.
  F_det_0    measured error-detected Bell fidelity of the error budget (joint MLE, RIDs
             112971/112965/112968); neither error changes it. The injection runs' F_h (0.998-0.999)
             uses one run's free-phase fringe amplitude, biased high by ~0.002 at these counts.
The plotted model is the mean of the epoch models weighted by their number of detection-off
blocks.
Uncertainty bands: parametric bootstrap of every calibration RID at its counting statistics, of
the two fractional beam-noise widths (Gaussian, fitted errors) and of F_det_0 (split normal with
its asymmetric bootstrap errors).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.linalg import expm
from scipy.optimize import curve_fit

from src.data.disk_cache import disk_cached
from src.analysis.calibrations.jz2_erasure import jz2_erasure_model
from src.analysis.error_injection.power_sweep import FIGURE_ID
from src.analysis.error_injection.model_common import BAND, load_error_budget_detected_fidelity, resample
from src.analysis.error_injection.qec_runs import (
    PHASE_AXIS, PREFIX, pooled_even_population, pooled_parity_amplitude,
)
from src.analysis.calibrations.raman_beam_noise import (
    SQUARE_BEAM_PADDING_PER_LOOP_S, beam0_power_noise_reference, fit_raman_area_noise,
)
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

# Recovery-calibration epochs: detection-off sweep blocks and their injection/J_z^2 calibrations.
EPOCHS = {
    "am": dict(data=(117868, 117871, 117873, 117881), detect=117863, raw=117864, jz2=117866),
    "pm": dict(data=(117977, 117981), detect=117969, raw=117971, jz2=117974),
    "pm2": dict(data=(118025,), detect=118020, raw=118021, jz2=118023),
}
LOCK_RID = 117626
LOCK_JZ2_RID = 117596
CALIBRATION_RIDS = tuple(e[k] for e in EPOCHS.values() for k in ("detect", "raw", "jz2")) \
    + (LOCK_RID, LOCK_JZ2_RID)
LOCK_TIME = 300e-6
# eps of exp(-i pi eps J_z1 J_z2) per unit setpoint change, in the sign convention of theta
ENTANGLING_PER_DELTA = -1.0
INJECT_CAL = 0.25
N_BOOT = 1000
SEED = 117863
TREATMENTS = ("raw", "corrected", "detected")

_M = np.arange(2.5, -3.0, -1.0)
_JP = np.diag(np.sqrt(2.5 * 3.5 - _M[1:] * (_M[1:] + 1)), 1)
_DECODE = expm(-1j * np.pi / 2 * (_JP + _JP.T) / 2)
_PAIR = (np.outer(_DECODE[:, 5], _DECODE[:, 5]) + np.outer(_DECODE[:, 0], _DECODE[:, 0])) / np.sqrt(2)
_JZ2_SUM = _M[:, None] ** 2 + _M[None, :] ** 2
_JZ_JZ = np.outer(_M, _M)
_CODE, _E1 = [0, 5], [1, 4]
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()
_BRIGHT = 5  # m = -5/2, the only level deshelved in the raw readout
_ANALYSIS_PHASES = np.array([0.0, 0.25, 0.5, 0.75])
_FRINGE = np.linalg.pinv(np.c_[np.ones(4), np.cos(2 * np.pi * _ANALYSIS_PHASES),
                               np.sin(2 * np.pi * _ANALYSIS_PHASES)])
_ANGLE_GRID = np.linspace(-2.0, 2.0, 2001)
_EPS_GRID = np.linspace(-0.04, 0.04, 81)


from src.analysis.error_injection.breakeven import crossover_summary


@dataclass
class PowerModelResult:
    calibration: Dict[str, Dict[str, float]]
    calibration_err: Dict[str, Dict[str, float]]
    weights: Dict[str, float]
    delta: np.ndarray
    expected: Dict[str, np.ndarray]
    lower: Dict[str, np.ndarray]
    upper: Dict[str, np.ndarray]

    breakeven: Optional[dict] = None


def _bell_pair(theta: np.ndarray, eps: np.ndarray = 0.0) -> np.ndarray:
    """Decoded Bell-pair amplitudes [..., m1, m2] after exp(-i theta (J_z1^2 + J_z2^2) - i pi eps J_z1 J_z2)."""
    theta, eps = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(eps, dtype=float))
    phase = np.exp(-1j * (theta[..., None, None] * _JZ2_SUM + np.pi * eps[..., None, None] * _JZ_JZ))
    return _DECODE.conj().T @ (phase * _PAIR) @ _DECODE.conj()


def _analysis_pulse(phase: float) -> np.ndarray:
    """Two-ion spin-cat analysis pulse; it maps each pair |m>, |-m> into itself."""
    jx, jy = (_JP + _JP.T) / 2, (_JP - _JP.T) / 2j

    def rotation(phi):
        return expm(-1j * np.pi / 2 * (np.cos(2 * np.pi * phi) * jx + np.sin(2 * np.pi * phi) * jy))

    # RF phase = analysis phase / (2 * 5) for the code pair (logical_qubit_gate).
    u = rotation(phase / 10) @ np.diag(np.exp(-1j * np.pi / 2 * _M ** 2)) @ rotation(phase / 10 + 0.25)
    return np.kron(u, u)


def _raw_outcomes(theta: np.ndarray, eps: np.ndarray = 0.0) -> np.ndarray:
    """P(0, 1, 2 bright ions) [..., setting, n] for the population setting and each analysis phase."""
    pair = _bell_pair(theta, eps)
    psi = pair.reshape(*pair.shape[:-2], 36)
    states = [psi] + [psi @ _analysis_pulse(phase).T for phase in _ANALYSIS_PHASES]
    bright = (np.arange(6) == _BRIGHT).astype(int)
    n_bright = (bright[:, None] + bright[None, :]).ravel()
    return np.stack([np.stack([(np.abs(s) ** 2)[..., n_bright == n].sum(axis=-1) for n in range(3)], axis=-1)
                     for s in states], axis=-2)


@lru_cache(maxsize=1)
def _raw_table() -> np.ndarray:
    """Raw outcome probabilities [angle, eps, setting * n] on (_ANGLE_GRID, _EPS_GRID)."""
    return np.stack([_raw_outcomes(_ANGLE_GRID, e).reshape(len(_ANGLE_GRID), -1) for e in _EPS_GRID], axis=1)


def _interpolated_raw(angles: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of the raw table; angles and eps broadcast."""
    table = _raw_table()
    t = (angles - _ANGLE_GRID[0]) / (_ANGLE_GRID[1] - _ANGLE_GRID[0])
    e = (eps - _EPS_GRID[0]) / (_EPS_GRID[1] - _EPS_GRID[0])
    if np.any(t < 0) or np.any(t > len(_ANGLE_GRID) - 1) or np.any(e < 0) or np.any(e > len(_EPS_GRID) - 1):
        raise ValueError("Angle or entangling-phase error outside the raw-readout table")
    t, e = np.broadcast_arrays(t, e)
    i, j = np.minimum(t.astype(int), len(_ANGLE_GRID) - 2), np.minimum(e.astype(int), len(_EPS_GRID) - 2)
    u, v = (t - i)[..., None], (e - j)[..., None]
    return ((1 - u) * (1 - v) * table[i, j] + u * (1 - v) * table[i + 1, j]
            + (1 - u) * v * table[i, j + 1] + u * v * table[i + 1, j + 1])


def ideal_raw_fidelity(theta: np.ndarray, sigma: float, eps: np.ndarray = 0.0) -> np.ndarray:
    """(P_0 + P_2 + A)/2 of the raw readout, averaged over a Gaussian angle spread sigma (rad)."""
    theta, eps = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(eps, dtype=float))
    p = np.einsum("...ks,k->...s", _interpolated_raw(theta[..., None] + sigma * _NODES, eps[..., None]), _WEIGHTS)
    p = p.reshape(*theta.shape, 5, 3)
    parity = p[..., 1:, 0] + p[..., 1:, 2] - p[..., 1:, 1]
    coef = parity @ _FRINGE.T
    return (p[..., 0, 0] + p[..., 0, 2] + np.hypot(coef[..., 1], coef[..., 2])) / 2


def decoded_pair_classes(theta: np.ndarray, eps: np.ndarray = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """(C, X) of the decoded Bell pair after the J_z^2 rotation theta and cross-phase error eps."""
    p = np.abs(_bell_pair(theta, eps)) ** 2
    code = p[..., _CODE, :][..., _CODE].sum(axis=(-2, -1))
    e1 = (p[..., _E1, :].sum(axis=(-2, -1)) + p[..., :, _E1].sum(axis=(-2, -1))
          - p[..., _E1, :][..., _E1].sum(axis=(-2, -1)))
    return code, e1


def noisy_classes(theta: np.ndarray, sigma: float, eps: np.ndarray = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """(C, X) averaged over a Gaussian angle spread sigma (rad) about theta."""
    code, e1 = decoded_pair_classes(np.asarray(theta, dtype=float)[..., None] + sigma * _NODES,
                                    np.asarray(eps, dtype=float)[..., None])
    return code @ _WEIGHTS, e1 @ _WEIGHTS


def beam1_area(run: NDScanRun) -> float:
    """Beam-1 J_z^2 area (rad): rectangular, on 2 us either side of each of the two gate loops."""
    with h5py.File(run.file_path, "r") as f:
        pi_time = float(f["archive/lines.raman1.pi_time"][()])
    loop = float(run.params[PREFIX + "pulse_time"]) + SQUARE_BEAM_PADDING_PER_LOOP_S
    return np.pi / (2 * pi_time) * 2 * loop


def beam_areas(run: NDScanRun) -> np.ndarray:
    return np.array([beam0_power_noise_reference(run)["total_area_rad"], beam1_area(run)])


def jz2_background(run: NDScanRun, sigma_turns: float) -> float:
    """Background erasure from a J_z^2-correction scan with the width fixed at sigma_turns."""
    # Unweighted: binomial weights from the data favour low erasure and bias bg down.
    x, y = run.axes["axis_0"], run.channels["Erasure"]
    popt, _ = curve_fit(lambda x, x0, bg: jz2_erasure_model(x, x0, sigma_turns, bg), x, y,
                        p0=(x[np.argmin(y)], 0.05), bounds=([-np.inf, 0.0], [np.inf, 0.95]))
    return float(popt[1])


def lock_slope(run: NDScanRun, jz2_run: NDScanRun, sigma_turns: float) -> float:
    """J_z^2 turns per unit beam-1 setpoint change at LOCK_TIME (erasure fit, x0 free)."""
    bg = jz2_background(jz2_run, sigma_turns)
    delta = run.axes[PREFIX + "power_noise"]
    lock = np.isclose(run.axes[PREFIX + "power_lock_time"], LOCK_TIME)
    erasure = run.channels["Erasure"]

    def model(x, k, x0):
        code, _ = noisy_classes(np.pi * (k * x - x0), np.pi * sigma_turns, ENTANGLING_PER_DELTA * x)
        return 1 - (1 - bg) * code

    popt, _ = curve_fit(model, delta[lock], erasure[lock], p0=(9.0, 0.0), bounds=([0.0, -0.5], [np.inf, 0.5]))
    return float(popt[0])


def _point(run: NDScanRun, inject: float, recovery: int) -> Tuple[float, float]:
    """Fidelity (A capped at 1) and erasure fraction at one injection and recovery setting."""
    m = np.isclose(run.axes[PREFIX + "inject_angle"], inject) & (run.axes[PREFIX + "recovery_on"] == recovery)
    phase = run.axes[PHASE_AXIS]
    p, _ = pooled_even_population([run], [m & (phase < 0)])
    a, _ = pooled_parity_amplitude([run], [m & (phase >= 0)])
    return (p + min(a, 1.0)) / 2, float(run.channels["Erasure"][m].mean())


def calibrate(runs: Dict[int, NDScanRun], fractions: np.ndarray, areas: Dict[int, np.ndarray],
              epoch: dict, f_det_0: float) -> Dict[str, float]:
    """One epoch's model inputs (see module docstring); `fractions` are the beams' area noise widths."""
    sigma = {rid: float(np.linalg.norm(fractions * a)) for rid, a in areas.items()}
    reference = epoch["data"][0]
    c = {"sigma0_rad": sigma[reference], "F_det_0": f_det_0}
    c["bg"] = jz2_background(runs[epoch["jz2"]], c["sigma0_rad"] / np.pi)
    c["k_cal"] = lock_slope(runs[LOCK_RID], runs[LOCK_JZ2_RID], sigma[LOCK_RID] / np.pi)
    c["k"] = c["k_cal"] * areas[reference][1] / areas[LOCK_RID][1]

    det, raw = runs[epoch["detect"]], runs[epoch["raw"]]
    (f0, c["E0"]), (fc, c["E_cal"]) = _point(det, 0.0, 0), _point(det, INJECT_CAL, 0)
    (c["F_hr"], e0_rec), (fc_rec, ec_rec) = _point(det, 0.0, 1), _point(det, INJECT_CAL, 1)
    c["F_h"] = (f0 + fc) / 2
    c["F_raw0"], raw_cal = _point(raw, 0.0, 0)[0], _point(raw, INJECT_CAL, 0)[0]
    c["raw_contrast"] = float(c["F_raw0"] / ideal_raw_fidelity(0.0, c["sigma0_rad"]))
    c["F_e"] = (raw_cal - (1 - c["E_cal"]) * c["F_h"]) / c["E_cal"]
    A = np.array([[1 - c["E0"], c["E0"] - c["bg"]], [1 - c["E_cal"], c["E_cal"] - c["bg"]]])
    c["h"], c["eta"] = (float(v) for v in np.linalg.solve(A, [1 - e0_rec, 1 - ec_rec]))
    H, R = c["h"] * (1 - c["E_cal"]), c["eta"] * (c["E_cal"] - c["bg"])
    c["F_r"] = (fc_rec * (H + R) - H * c["F_hr"]) / R
    code, e1 = noisy_classes(INJECT_CAL, c["sigma0_rad"])
    c["r_cal"] = float(1 - e1 / (1 - code))
    c["check_raw_cal"] = raw_cal
    c["check_raw_cal_model"] = float(c["raw_contrast"] * ideal_raw_fidelity(INJECT_CAL, c["sigma0_rad"]))
    c["check_raw_corrected_cal"] = _point(raw, INJECT_CAL, 1)[0]
    c["check_raw_corrected_cal_model"] = H * c["F_hr"] + R * c["F_r"] + (1 - H - R) * c["F_e"]
    return c


def expected_fidelity(delta: np.ndarray, c: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Raw, corrected and detected fidelity at setpoint change delta (fraction)."""
    delta = np.asarray(delta, dtype=float)
    theta, eps = np.pi * c["k"] * delta, ENTANGLING_PER_DELTA * delta
    code, e1 = noisy_classes(theta, c["sigma0_rad"], eps)
    E = 1 - (1 - c["bg"]) * code
    eta = c["eta"] / c["r_cal"] * (1 - e1 / (1 - code))
    H, R = c["h"] * (1 - E), eta * (E - c["bg"])
    raw = c["raw_contrast"] * ideal_raw_fidelity(theta, c["sigma0_rad"], eps)
    corrected = H * c["F_hr"] + R * c["F_r"] + (1 - H - R) * c["F_e"]
    return {k: np.clip(v, 0.0, 1.0) for k, v in zip(TREATMENTS, (raw, corrected, np.full_like(E, c["F_det_0"])))}


def combined_fidelity(delta: np.ndarray, cals: Dict[str, Dict[str, float]],
                      weights: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Block-weighted mean of the epoch models."""
    per = {name: expected_fidelity(delta, c) for name, c in cals.items()}
    return {k: sum(weights[name] * per[name][k] for name in cals) for k in TREATMENTS}


def _check_settings(runs: Dict[int, NDScanRun], figure_id: Optional[str]) -> None:
    """Each epoch's calibration runs must share the gate and recovery settings of its sweep blocks."""
    keys = ("pulse_time", "ramp_frac", "det_up", "dur_up", "branch_phase", "p_up", "order", "e1_swap")
    for epoch in EPOCHS.values():
        ref = load_experiment(epoch["data"][0], figure_id=figure_id)
        others = [load_experiment(rid, figure_id=figure_id) for rid in epoch["data"][1:]]
        for run in others + [runs[epoch[k]] for k in ("detect", "raw", "jz2")]:
            diff = [k for k in keys if run.params.get(PREFIX + k) != ref.params.get(PREFIX + k)]
            if diff:
                raise ValueError(f"RID {run.rid} differs from RID {ref.rid} in {diff}")


@disk_cached()
def analyze_power_model(delta: np.ndarray, figure_id: Optional[str] = FIGURE_ID,
                        n_boot: int = N_BOOT, seed: int = SEED) -> PowerModelResult:
    """Calibrate every epoch and bootstrap the block-weighted curves on `delta` (setpoint fraction)."""
    runs = {rid: load_experiment(rid, figure_id=figure_id) for rid in CALIBRATION_RIDS}
    _check_settings(runs, figure_id)
    beams = fit_raman_area_noise(figure_id=figure_id)["beams"]
    fractions = np.array([b["fractional_area_std"] for b in beams])
    fraction_errs = np.array([b["fractional_area_std_err"] for b in beams])
    areas = {rid: beam_areas(load_experiment(rid, figure_id=figure_id))
             for rid in [e["data"][0] for e in EPOCHS.values()] + [LOCK_RID]}
    blocks = sum(len(e["data"]) for e in EPOCHS.values())
    weights = {name: len(e["data"]) / blocks for name, e in EPOCHS.items()}

    delta = np.asarray(delta, dtype=float)
    f_det, f_det_plus, f_det_minus = load_error_budget_detected_fidelity()
    cal = {name: calibrate(runs, fractions, areas, e, f_det) for name, e in EPOCHS.items()}
    expected = combined_fidelity(delta, cal, weights)
    rng = np.random.default_rng(seed)
    boot_cal: List[Dict[str, Dict[str, float]]] = []
    curves = {k: [] for k in TREATMENTS}
    for _ in range(n_boot):
        resampled = {rid: resample(run, rng) for rid, run in runs.items()}
        noise = rng.normal(fractions, fraction_errs)
        z = rng.standard_normal()
        f_det_b = min(f_det + z * (f_det_plus if z > 0 else f_det_minus), 1.0)
        b = {name: calibrate(resampled, noise, areas, e, f_det_b) for name, e in EPOCHS.items()}
        boot_cal.append(b)
        for k, v in combined_fidelity(delta, b, weights).items():
            curves[k].append(v)
    lower, upper = {}, {}
    for k in TREATMENTS:
        lower[k], upper[k] = np.percentile(np.asarray(curves[k]), BAND, axis=0)
    cal_err = {name: {k: float(np.std([b[name][k] for b in boot_cal], ddof=1)) for k in c}
               for name, c in cal.items()}
    result = PowerModelResult(cal, cal_err, weights, delta, expected, lower, upper)
    result.breakeven = crossover_summary(delta, expected, curves)
    return result
