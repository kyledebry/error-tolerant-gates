"""Spin-5/2 cat codewords and their protection against entangling-gate and memory errors.

The code is the one of the paper: |0_L> = |-5/2>_X, |1_L> = |+5/2>_X, with error shells
|∓3/2>_X (E1) and |∓1/2>_X (E2) reached by powers of J_z. The phase-fixed codewords and the
ideal recovery (one 2x6 Kraus operator per shell) come from
``src.simulation.spin_cat_code.spin_cat_recovery``.

Each channel acts on the encoded logical Bell state (|00> - i|11>)/sqrt(2) of two ions, the
target of the logical entangling gate (``spin_cat_bell_target``). Error ensembles are
represented as purifications over orthogonal records, with Gauss-Hermite quadrature
for Gaussian fluctuations and Fock-state weights for thermal mixtures.
``analyze_spin_cat_purification`` returns the raw Bell infidelity, the infidelity after ideal local
recovery on both ions, and the undetected infidelity after accepting only the code space on
both ions, from squared norms of orthogonal components (no near-unit subtraction).

Channels (S = J_z1 + J_z2 couples to the COM mode, D = J_z1 - J_z2 to the stretch mode;
motional heating and force amplitude are in the main text, ``ultimate_limits``):
  drift    gate-mode frequency offset δ ~ N(0, σ²), held for the whole echoed OxSmooth gate:
           residual displacement α(δ) and geometric-phase error θ(δ) + π/2 from
           ``mode_drift.integrate_gate``; the motion is traced out as in
           ``beam_path_displacement.displacement_channel_metrics``
  spec     thermal Debye–Waller modulation of the gate force by the axial stretch mode;
           occupation-dependent S² phase with the mean phase calibrated out
  scatter  Raman scattering through P3/2 on either ion, probability γ per ion averaged over m:
           a fraction B_D = 0.0587 returns to D5/2 (``d52_returns`` operators: both
           beams, all photon polarizations, elastic interference kept; recoil neglected), the
           rest decays to S1/2 or D3/2 and is flagged; no-jump branch with the m-dependent rate
  area     common Raman J_z² pulse-area noise: exp(-iε(J_z1² + J_z2²))
  unequal  static force imbalance ε at fixed mean force: exp(-i(π/2)[(S + εD)² - S²])
  temperature driven-mode thermal occupation; occupation-dependent closed-gate
           phase from the exact first-sideband matrix elements, with one
           common mean-phase calibration (``driven_mode_temperature``)
  oold     beyond the Lamb-Dicke approximation: the all-orders simulation of the applied
           gate (RID 114204, ``beyond_lamb_dicke``) gives each M branch a phase error and a
           residual motional state; both are scaled by λ (leading order in η², λ = 1 is the
           applied gate). At each λ the gate is re-tuned for the lowest raw Bell infidelity:
           a gate-time change (geometric phase a·M²) and a detuning change (closing
           displacement M·β); evaluated with ``logical_metrics_from_oold_branches``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict

import numpy as np

from src.data.disk_cache import disk_cached
from src.simulation.spin_cat_code import spin_cat_recovery, spin_matrices

J = 2.5
DIM = 6


@lru_cache(maxsize=1)
def operators():
    """J_x, J_y, J_z (Jz basis, m = +5/2 ... -5/2)."""
    return spin_matrices(J)


@lru_cache(maxsize=1)
def codewords() -> np.ndarray:
    """Recovery-basis codewords with Jx eigenvalues +J, −J, in that order."""
    code, _ = spin_cat_recovery()
    return code


def codeword_amplitudes() -> Dict[str, np.ndarray]:
    """Manuscript codeword amplitudes in descending Jz order."""
    # The manuscript calls −J logical zero and fixes the m = −J amplitude positive.
    code = codewords()[:, ::-1]
    amplitudes = (code * np.exp(-1j * np.angle(code[-1, :]))).real
    return {"0": amplitudes[:, 0], "1": amplitudes[:, 1]}


def _diag():
    """Diagonal J_z values of ion 1 and ion 2 on the 36-dim two-ion J_z basis."""
    m = np.diag(operators()[2]).real
    return np.kron(m, np.ones(DIM)), np.kron(np.ones(DIM), m)


def bell_phase_noise(phase_fn, sigma: float, nodes: int = 80, two_d: bool = False) -> dict:
    """Bell metrics for quasi-static diagonal phases ``phase_fn(σ·x[, σ·y])`` (Gaussian x, y)."""
    from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_bell_target

    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    target = spin_cat_bell_target()
    if two_d:
        cols = [np.sqrt(wi * wj) * np.exp(-1j * phase_fn(sigma * xi, sigma * xj)) * target
                for xi, wi in zip(x, w) for xj, wj in zip(x, w)]
    else:
        cols = [np.sqrt(wi) * np.exp(-1j * phase_fn(sigma * xi)) * target for xi, wi in zip(x, w)]
    amps = np.column_stack(cols)
    amps /= np.linalg.norm(amps)
    r = analyze_spin_cat_purification(amps, target)
    return dict(raw=r["infidelity"], corrected=r["error_corrected_infidelity"],
                detected=r["postselected_infidelity"], rejected=r["erasure_probability"])


@lru_cache(maxsize=1)
def _drift_tables():
    """α(δ) and θ(δ) of the echoed gate on a sinh-spaced grid of mode-frequency offsets (Hz)."""
    from scipy.interpolate import CubicSpline

    from src.analysis.error_channels.mode_drift import calibrate_force, integrate_gate

    scale = calibrate_force()
    grid = 3.0 * np.sinh(np.linspace(-np.arcsinh(25000 / 3.0), np.arcsinh(25000 / 3.0), 341))
    vals = [integrate_gate(lambda t, d=d: 2 * np.pi * d * t, force_scale=scale) for d in grid]
    alpha = np.array([abs(a) for a, _ in vals])
    theta = np.array([th for _, th in vals]) + np.pi / 2
    return CubicSpline(grid, alpha), CubicSpline(grid, theta)


def bell_mode_drift(sigma_hz: float, nodes: int = 40, motion_nodes: int = 24) -> dict:
    """Quasi-static gate-mode frequency offset δ ~ N(0, σ²) (Hz) over the whole gate."""
    from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_bell_target

    alpha_of, theta_of = _drift_tables()
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    y, v = np.polynomial.hermite.hermgauss(motion_nodes)
    v = v / np.sqrt(np.pi)
    target = spin_cat_bell_target()
    m1, m2 = _diag()
    mm = (m1 + m2)[:, None]
    cols = []
    for xi, wi in zip(x, w):
        d = sigma_hz * xi
        a, th = float(alpha_of(d)), float(theta_of(d))
        # motion traced out: Gaussian rotation in M with variance |α|² (displacement_channel_metrics)
        cols.append(np.sqrt(wi * v)[None, :] * target[:, None]
                    * np.exp(1j * (th * mm ** 2 + mm * np.sqrt(2) * a * y[None, :])))
    amps = np.hstack(cols)
    amps /= np.linalg.norm(amps)
    r = analyze_spin_cat_purification(amps, target)
    return dict(raw=r["infidelity"], corrected=r["error_corrected_infidelity"],
                detected=r["postselected_infidelity"], rejected=r["erasure_probability"])


@lru_cache(maxsize=1)
def _return_kraus():
    """Jump operators (6x6, descending m) for scattering back into D5/2 and the mean rate."""
    from src.analysis.error_channels.d52_returns import scattering_operators

    c = scattering_operators()
    jumps = []
    for b in range(c.shape[1]):
        for q in range(c.shape[2]):
            for di, delta in enumerate(range(-2, 3)):
                L = np.zeros((DIM, DIM), complex)
                for src in range(DIM):
                    dst = src - delta
                    if 0 <= dst < DIM:
                        L[dst, src] = c[src, b, q, di]
                if np.any(L):
                    jumps.append(L)
    rate = sum(L.conj().T @ L for L in jumps).real
    return jumps, float(np.mean(np.diag(rate))), np.diag(rate)


def bell_raman_scattering(gamma: float) -> dict:
    """Each ion Raman-scatters off P3/2 with m-averaged probability γ.

    The total scattering rate of |m> follows the D5/2 return rate (the P3/2 branching does not
    depend on m). A fraction B_D returns to D5/2 through the ``d52_returns`` jump
    operators; the rest decays to S1/2 or D3/2, leaves the manifold and is always flagged.
    Leaked trials count as wrong for raw and corrected, and are rejected by detection.
    """
    from src.analysis.calibrations.raman_scattering import BRANCHING_RATIO_D52
    from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_bell_target

    jumps, mean_rate, rate = _return_kraus()
    kraus = [np.diag(np.sqrt(1 - gamma * rate / mean_rate))]  # no scattering
    kraus += [np.sqrt(gamma * BRANCHING_RATIO_D52 / mean_rate) * L for L in jumps]  # back to D5/2
    target = spin_cat_bell_target()
    amps = np.column_stack([np.kron(k1, k2) @ target for k1 in kraus for k2 in kraus])
    kept = float(np.linalg.norm(amps) ** 2)  # neither ion left D5/2
    r = analyze_spin_cat_purification(amps / np.sqrt(kept), target)
    leak = 1 - kept
    return dict(raw=leak + kept * r["infidelity"],
                corrected=leak + kept * r["error_corrected_infidelity"],
                detected=r["postselected_infidelity"],
                rejected=leak + kept * r["erasure_probability"])


@lru_cache(maxsize=1)
def _oold_branches():
    """Exact-order final motional branches (n x 11, M = -5..5) of the applied gate and its sign."""
    import glob

    from config import RESULTS_DIR
    from src.analysis.error_channels.beyond_lamb_dicke import get_experimental_oold

    ((_, (_, result)),) = get_experimental_oold().items()
    path = glob.glob(str(RESULTS_DIR / "simulations" / f"oold_rids_*_{result['cache_key']}.npz"))[0]
    with np.load(path) as saved:
        return np.asarray(saved["exact_final_motional_branches"]), int(result["settings"]["detuning_sign"])


def _oold_scaled_branches(scale: float) -> np.ndarray:
    """Applied-gate branches with the deviation from the ideal gate scaled by ``scale``."""
    branches, sign = _oold_branches()
    m = np.arange(-5, 6)
    ideal = np.exp(-1j * sign * np.pi / 2 * m ** 2)
    c = branches[0]
    resid = branches.copy()
    resid[0] = 0.0
    scaled = scale * resid
    scaled[0] = ideal * np.abs(c) * np.exp(1j * scale * np.angle(c / ideal))
    return scaled / np.linalg.norm(scaled, axis=0)


def _retuned(branches: np.ndarray, params) -> np.ndarray:
    """Gate re-tuned: geometric phase a·M² (gate time) and closing displacement M·β (detuning)."""
    from scipy.linalg import expm

    a, br, bi = params
    n = branches.shape[0]
    lower = np.diag(np.sqrt(np.arange(1, n)), 1)
    gen = (br + 1j * bi) * lower.T - (br - 1j * bi) * lower
    out = np.empty_like(branches)
    for k, m in enumerate(range(-5, 6)):
        out[:, k] = np.exp(-1j * a * m ** 2) * (expm(m * gen) @ branches[:, k])
    return out


@lru_cache(maxsize=256)
def bell_oold(scale: float, retune: bool = True) -> dict:
    """Out-of-Lamb-Dicke error of the applied gate with its deviation scaled by ``scale``.

    With ``retune`` the gate time and detuning are re-optimized at each scale for the lowest
    raw Bell infidelity, as in the experimental tune-up (``_retuned``).
    """
    from scipy.optimize import minimize

    from src.analysis.error_channels.beyond_lamb_dicke import logical_metrics_from_oold_branches

    _, sign = _oold_branches()
    branches = _oold_scaled_branches(scale)
    params = np.zeros(3)
    if retune:
        def objective(x):
            raw = logical_metrics_from_oold_branches(_retuned(branches, x * 1e-3), sign)["infidelity"]
            return np.log(max(raw, 1e-300))

        best = minimize(objective, params, method="Nelder-Mead",
                        options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000, initial_simplex=np.vstack(
                            [np.zeros(3), np.eye(3) * max(scale, 0.05)])))
        params = best.x * 1e-3
    r = logical_metrics_from_oold_branches(_retuned(branches, params), sign)
    return dict(raw=r["infidelity"], corrected=r["error_corrected_infidelity"],
                detected=r["postselected_infidelity"], rejected=r["erasure_probability"],
                retune_phase=float(params[0]), retune_displacement=complex(params[1], params[2]))


def _spectator_calibration() -> dict:
    """COM gate with the axial stretch mode as spectator (the Bell budget's spectator row)."""
    from src.analysis.error_channels.spectator_modes import spectator_eta_squared

    return dict(gate_mode="com", eta_squared=spectator_eta_squared()["stretch"])


def bell_spectator_temperature(nbar: float) -> dict:
    """Sweep stretch occupation at the archived geometry, recalibrating the mean phase."""
    from src.analysis.error_channels.spectator_modes import thermal_spectator_errors

    case = _spectator_calibration()
    cutoff = max(48, int(np.ceil(32 * np.log(10) / np.log1p(1 / nbar)))) if nbar > 0 else 48
    r = thermal_spectator_errors(nbar, case["eta_squared"], gate_mode=case["gate_mode"],
                                 n_max=cutoff)["metrics"]
    return dict(raw=r["raw"], corrected=r["error_corrected"],
                detected=r["error_detected"], rejected=r["rejection_probability"])


def _illumination_operating_point() -> tuple:
    """Mean beam areas (rad) of the SSB blocks and the fitted half-differences of the two beams with errors."""
    from src.analysis.calibrations.raman_intensity_noise import raman_rabi_split
    from src.analysis.error_budget.ssb_raman_rows import FIGURE_ID, operating_point

    split = raman_rabi_split(FIGURE_ID)
    fits = [split[beam]["two_ion"]["delta_with_one_ion_sigma"] for beam in ("Raman0", "Raman1")]
    return (tuple(operating_point()["mean_beam_areas_rad"]), tuple(f["delta"] for f in fits),
            tuple(f["delta_err_total"] for f in fits))


def bell_unequal_illumination(imbalance: float) -> dict:
    """Bell error for a static intensity half-difference ``imbalance`` of beam 0 between the ions.

    Beam 1's half-difference is in the fitted ratio to beam 0's, with the same ion brighter in both beams. Each
    beam's differential tensor light shift, at the mean beam areas of the SSB blocks, and the force imbalance act
    together, as in the SSB budget row (``src.analysis.error_budget.ssb_raman_rows.raman_gate_error``)."""
    from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_bell_target

    (a0, a1), (d0, d1), _ = _illumination_operating_point()
    h0, h1 = imbalance, imbalance * d1 / d0
    m1, m2 = _diag()
    g1, g2 = np.sqrt((1 + h0) * (1 + h1)), np.sqrt((1 - h0) * (1 - h1))
    phase = (a0 * h0 + a1 * h1) * (m1 ** 2 - m2 ** 2) + (np.pi / 2) * ((g1 * m1 + g2 * m2) ** 2 - (m1 + m2) ** 2)
    target = spin_cat_bell_target()
    r = analyze_spin_cat_purification((np.exp(-1j * phase) * target)[:, None], target)
    return dict(raw=r["infidelity"], corrected=r["error_corrected_infidelity"],
                detected=r["postselected_infidelity"], rejected=r["erasure_probability"])


@dataclass(frozen=True)
class Channel:
    key: str
    title: str
    metrics: Callable[[float], dict]
    strengths: np.ndarray


def channels() -> Dict[str, Channel]:
    """Two-ion channels; strength grids span raw Bell infidelities beyond 1e-4 to 1e-1."""
    m1, m2 = _diag()
    from src.analysis.error_channels.driven_mode_temperature import finite_temperature_metrics
    grid = np.geomspace(1e-4, 3.0, 120)
    thermal_grid = np.geomspace(1e-5, 30., 120)

    return {c.key: c for c in (
        Channel("drift", "Mode-frequency drift", bell_mode_drift, np.geomspace(0.8, 2000.0, 64)),
        Channel("spec", "Spectator mode", bell_spectator_temperature, thermal_grid),
        Channel("scatter", "Raman scattering", bell_raman_scattering,
                np.geomspace(5e-8, 0.1, 54)),
        Channel("area", r"Raman $\hat J_z^2$ area", lambda v: bell_phase_noise(
            lambda t: t * (m1 ** 2 + m2 ** 2), v), grid / 6.25),
        Channel("unequal", "Unequal illumination", bell_unequal_illumination,
                np.geomspace(1e-6, 0.03, 160)),
        Channel("temperature", "Finite temperature", finite_temperature_metrics, thermal_grid),
        Channel("oold", "Beyond Lamb–Dicke", bell_oold, np.geomspace(0.02, 32, 54)),
    )}


def _ssb_oold_reference() -> tuple:
    """Bell-target errors from the all-orders SSB propagation with COM thermometry (``ssb_motion.thermal_channel``)."""
    from src.analysis.error_channels import ssb_motion

    values = [part["bell_raw"] for part in ssb_motion.thermal_channel()["parts"]]
    return values[0], min(values), max(values)


def gate_estimates() -> Dict[str, tuple]:
    """Raw infidelity and bounds for each isolated channel at the SSB operating point."""
    from src.analysis.error_channels.driven_mode_temperature import temperature_calibration
    from src.analysis.calibrations.raman_beam_noise import ssb_raman_calibration
    from src.analysis.error_budget.ssb_budget import component_rows, total

    rows = {row["key"]: row for row in component_rows()}
    scattering = total([rows["scattering_loss"], rows["d52_returns"]], "raw")
    raman = ssb_raman_calibration()
    sigma, error = raman["sigma_angle_rad"], raman["sigma_angle_err_rad"]
    m1, m2 = _diag()
    local_squares = m1**2 + m2**2
    area = tuple(bell_phase_noise(lambda angle: angle * local_squares, width)["raw"]
                 for width in (sigma, max(0.0, sigma - error), sigma + error))
    stages = {"drift": rows["motion_mode_drift"]["raw"],
              "spec": rows["spectator_modes"]["raw"], "scatter": scattering,
              "unequal": rows["raman_illumination"]["raw"]}
    estimates = {key: (stage["value"], stage["low"], stage["high"]) for key, stage in stages.items()}
    estimates.update(area=area, temperature=temperature_calibration()["estimate"], oold=_ssb_oold_reference())
    return estimates


@lru_cache(maxsize=4)
@disk_cached()
def channel_curves(points_range=(2e-7, 1e-1)) -> Dict[str, Dict[str, np.ndarray]]:
    """Metrics versus raw Bell infidelity for every channel over ``points_range``.

    One computed point beyond each end is kept so plotted curves run past the axes.
    """
    lo, hi = points_range
    out = {}
    for key, ch in channels().items():
        rows = [ch.metrics(float(v)) for v in ch.strengths]
        cur = {m: np.array([r[m] for r in rows]) for m in ("raw", "corrected", "detected", "rejected")}
        raw = cur["raw"]
        if raw[0] >= lo or raw.max() <= hi:
            raise ValueError(f"{key}: strengths do not span raw infidelity {lo:g} to {hi:g}")
        first = int(np.flatnonzero(raw < lo)[-1])
        last = int(np.flatnonzero(raw > hi)[0])
        out[key] = {m: v[first:last + 1] for m, v in cur.items()}
    return out


def scaling_exponent(raw: np.ndarray, other: np.ndarray, upto: float = 1e-3) -> float:
    """Log-log slope of ``other`` versus ``raw`` for raw < ``upto`` (nan if not resolvable)."""
    m = (raw < upto) & (other > 1e-30)
    if m.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(raw[m]), np.log(other[m]), 1)[0])
