"""Motional error channels of the SSB gate at the operating point of the 69 SSB blocks.

Gate model (one force loop): two ions on the axial centre-of-mass (COM) mode, force diagonal in M = m1 + m2, all
orders of the Lamb-Dicke expansion and no rotating-wave approximation (carrier and counter-rotating terms kept).
The shaped beam's amplitude is a sin ramp of length r T - 200 ns (square root of its sin^2 intensity ramp), the
detuning follows the OxSmooth profile with detunings in units of 1 / (T (1 - 2 r)). One gate is two loops, force
-M then +M, separated by the RF echo gap. Times in microseconds and angular frequencies in rad / us inside the
propagators.

Operating point, from the 69 ``GateHistoricalFixedSSB`` blocks RIDs 147781-155626 (20-26 Nov 2026), exposure-weighted
(``src.analysis.benchmarking.ssb_blocks.block_settings``): loop time, ramp fraction, measured COM frequency
(``volt.frequency_measured``), RF pi time; the detuning limits of the profile from each block's
``ssb.waveform_snapshot``. The gate force is calibrated in the model itself: the Rabi rate that minimises the
ground-state Bell-gate infidelity at that loop time and mode frequency (``calibrated_rabi``).

Channels, each averaged over the 12 symmetric stabilizer inputs of the SSB sequence (isolated first-order
allocations, no repeated-gate motional memory):
  * ``thermal_channel``: exact two-loop propagation with the COM thermal mixture of SidebandThermometry RID 142379;
  * ``heating_channel``: linear-force diffusion at the heating rate from RIDs 142379 / 142378 (delay_time apart);
  * ``mode_drift_channel``: static Gaussian COM-frequency offsets with the exposure-weighted precision of the latest
    valid mode-frequency scan before each block (MotionalCatContrastVsPulseTime RIDs 147756-155538, 20-26 Nov 2026);
  * ``vibration_channel``: beat-phase noise from the six interferometer beam-path records in
    ``data/inputs/beam_path_displacement``;
  * ``spectator_channel``: Debye-Waller noise from the axial stretch mode, thermometry RID 142495.
The three SidebandThermometry runs were taken on 17 Nov 2026, the last COM and stretch thermometry before the blocks.
"""

from __future__ import annotations

import base64
import json
from collections import defaultdict
from functools import lru_cache
from math import comb
from typing import Callable, Dict, List

import h5py
import numpy as np
from scipy.integrate import cumulative_simpson, cumulative_trapezoid, simpson, solve_ivp
from scipy.linalg import expm
from scipy.optimize import curve_fit, minimize_scalar

from config import RAW_DATA_DIR, REPO_ROOT
from config.motional import COM_FREQUENCY_HZ
from src.data.disk_cache import disk_cached
from src.analysis.error_channels.beam_path_displacement import DEFAULT_WAVELENGTH_M, load_displacement
from src.analysis.error_channels.mode_drift import build_oxsmooth_profiles
from src.analysis.error_channels.spectator_modes import spectator_eta_squared, thermal_spectator_errors
from src.analysis.benchmarking.ssb_blocks import operating_calibrations
from src.data.loader import fetch_experiment
from src.simulation.spin_cat_code import spin_cat_recovery

HBAR, AMU = 1.054571817e-34, 1.66053906660e-27
ION_MASS_AMU = 39.96259085022  # 40Ca+
RAMAN_WAVELENGTH_M = 860e-9  # Raman beam wavelength; the two beams' wavevector difference is sqrt(2) 2 pi / lambda
# Fixed SSB-kernel time between the end of the first force loop and the start of the second, besides the RF pi pulse
# (echo-slot padding and pulse-switching delays of the gate sequence).
FORCE_GAP_EXTRA_S = 29e-6
N_FOCK = 48  # Fock levels of the loop propagation
N_THERMAL = 5  # initial Fock levels of the thermal mixture
TOLERANCE = 1e-10  # ODE relative and absolute tolerance
THERMOMETRY_RIDS = dict(com=142379, com_delayed=142378, stretch=142495)
MODE_SCAN_RIDS = (147756, 155538)  # first and last MotionalCatContrastVsPulseTime run of the data set
DISPLACEMENT_DIR = REPO_ROOT / "data/inputs/beam_path_displacement"
DISPLACEMENT_FILES = tuple(f"data/inputs/beam_path_displacement/interferometer_med_{i:03d}_displacement.npz"
                           for i in range(6))
VIBRATION_WINDOWS, VIBRATION_SEED = 200, 20261116

# ---------------------------------------------------------------------------------------------------------------
# Two spin-5/2 ions in the binomial code: code isometry, ideal gate exp(i pi M^2 / 2), stabilizer inputs

C = np.kron(*[spin_cat_recovery()[0]] * 2)
Z = np.linspace(2.5, -2.5, 6)
M = np.add.outer(Z, Z).ravel()
IDEAL = np.exp(.5j * np.pi * M * M)
INITIAL = C[:, 0]
TARGET = IDEAL * INITIAL


def symmetric_stabilizer_inputs() -> List[np.ndarray]:
    """The twelve-state orbit of |00> under collective Clifford generators and the ideal gate, encoded."""
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]])
    rotations = [np.kron(expm(-.25j * np.pi * p), expm(-.25j * np.pi * p)) for p in [x, y]]
    rotations.append(C.conj().T @ (IDEAL[:, None] * C))
    states = [np.array([1, 0, 0, 0], complex)]
    cursor = 0
    while cursor < len(states):
        s = states[cursor]
        cursor += 1
        for u in rotations:
            candidate = u @ s
            if all(abs(np.vdot(candidate, old)) < 1 - 1e-9 for old in states):
                states.append(candidate)
        if len(states) > 12:
            raise ValueError("Unexpected stabilizer orbit")
    if len(states) != 12:
        raise ValueError("Unexpected stabilizer orbit")
    return [C @ s for s in states]


SSS = symmetric_stabilizer_inputs()


def metrics(gram: np.ndarray) -> Dict[str, float]:
    """Raw and detected (code-projected, conditional) gate error of a spin channel with motional Gram matrix
    ``gram`` (rho -> gram * rho elementwise), averaged over the twelve stabilizer inputs."""
    if not np.all(np.isfinite(gram)):
        raise ValueError("Non-finite motional channel")
    accepted, correct = [], []
    for state in SSS:
        rho = state[:, None] * gram * state.conj()[None, :]
        target = IDEAL * state
        accepted.append(float(np.trace(C.conj().T @ rho @ C).real))
        correct.append(float(np.vdot(target, rho @ target).real))
    a, c = np.mean(accepted), np.mean(correct)
    return dict(raw=max(0, float(1 - c)), detected=max(0, float(1 - c / a)))


# ---------------------------------------------------------------------------------------------------------------
# Gate-shape model


def ld_param(omega_rad_s: float, n_ions: int = 2) -> float:
    """COM Lamb-Dicke parameter of the Raman force at mode angular frequency ``omega_rad_s``."""
    z0 = np.sqrt(HBAR / (2 * n_ions * ION_MASS_AMU * AMU * omega_rad_s))
    return z0 * (2 * np.pi / RAMAN_WAVELENGTH_M) * np.sqrt(2)


def displacement_parts(n: int, eta: float, pad: int = 60):
    """exp(i eta (a + a^dag)) - 1 on n levels, split by parity of (row - column)."""
    a = np.diag(np.sqrt(np.arange(1, n + pad)), 1).astype(complex)
    d = expm(1j * eta * (a + a.conj().T))[:n, :n] - np.eye(n)
    r = np.arange(n)
    even = (r[:, None] - r[None, :]) % 2 == 0
    return np.where(even, d, 0), np.where(even, 0, d)


class Shape:
    """Amplitude and integrated detuning phase of one loop of length T (us), ramp fraction r, OxSmooth detunings
    between lo and hi."""

    def __init__(self, T, r, lo, hi, samples=32001):
        self.T, self.r, self.lo, self.hi = T, r, lo, hi
        self.grid = np.linspace(0.0, T, samples)
        if r == 0:
            self.ramp = 0.0
            self.phase = -2 * np.pi * self.grid / T
        else:
            _, ff = build_oxsmooth_profiles(T * 1e-6, r, hi, lo)
            freq = np.array([ff(x * 1e-6) for x in self.grid])
            dt = self.grid[1] - self.grid[0]
            self.phase = np.concatenate([[0.0], np.cumsum(-np.pi / T * (freq[:-1] + freq[1:]) * dt)])
            self.ramp = r * T - 0.2

    def amp(self, t):
        if self.ramp == 0:
            return 1.0
        if t < self.ramp:
            return np.sin(np.pi * t / (2 * self.ramp))
        if t > self.T - self.ramp:
            return np.sin(np.pi * (self.T - t) / (2 * self.ramp))
        return 1.0

    def ph(self, t):
        return np.interp(t, self.grid, self.phase)


def propagate_loop(shape: Shape, rabi: float, force: int, psi: np.ndarray, omega: float, parts,
                   tol: float = TOLERANCE) -> np.ndarray:
    """Propagate motional states ``psi`` (n x k, interaction picture of the mode at ``omega`` rad / us) through
    one loop with signed force ``force`` (= M) and Rabi rate ``rabi`` (rad / us)."""
    if force == 0:
        return psi
    de, do = parts
    n, k = psi.shape
    levels = np.arange(n)

    def rhs(t, y):
        u = y.reshape(n, k)
        z = shape.amp(t) * rabi / 2 * np.exp(-1j * (np.pi / 2 + omega * t + shape.ph(t)))
        p = np.exp(1j * levels * omega * t)
        v = p.conj()[:, None] * u
        return (-1j * force * p[:, None] * (2 * z.real * (de @ v) + 2j * z.imag * (do @ v))).ravel()

    sol = solve_ivp(rhs, (0, shape.T), psi.ravel(), method="DOP853", rtol=tol, atol=tol,
                    max_step=np.pi / (4 * omega))
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1].reshape(n, k)


def gate_columns(shape: Shape, rabi: float, omega: float, parts, columns: int, tol: float = TOLERANCE):
    """Final states of the lowest ``columns`` Fock states after the two loops (force -M, then +M), M = -5..5."""
    n = parts[0].shape[0]
    out = {}
    for m in range(-5, 6):
        psi = np.eye(n, columns, dtype=complex)
        for force in (-m, m):
            psi = propagate_loop(shape, rabi, force, psi, omega, parts, tol)
        out[m] = psi
    return out


BELL_WEIGHTS = np.array([comb(10, j) for j in range(11)]) / 1024  # |M| distribution of the Bell input
MS = np.arange(-5, 6)


def bell_infidelity(columns: Dict[int, np.ndarray]) -> float:
    """Bell-gate infidelity from the motional ground state, given the M branches of ``gate_columns``."""
    b = np.array([columns[m][:, 0] / np.linalg.norm(columns[m][:, 0]) for m in MS]).T
    q = b @ (BELL_WEIGHTS * np.exp(-0.5j * np.pi * MS ** 2))
    return max(0.0, 1 - float(np.sum(abs(q) ** 2)))


def linear_force(shape: Shape) -> float:
    """First-order (Lamb-Dicke) force per us giving the pi/2 gate phase over two loops of ``shape``."""
    t = shape.grid
    v = -1j * np.array([shape.amp(x) for x in t]) * np.exp(-1j * shape.phase)
    alpha = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * (t[1] - t[0]))])
    return np.sqrt(np.pi / (4 * abs(np.trapezoid(np.imag(np.conj(alpha) * v), t))))


@disk_cached()
def calibrated_rabi(loop_s: float, mode_frequency_hz: float, ramp_fraction: float, min_det: float,
                    max_det: float) -> Dict:
    """Rabi rate (rad / us) minimising ``bell_infidelity`` at this loop time and COM frequency: the model's gate
    calibration. Bounded Brent search within -3 % / +7 % of the first-order force."""
    omega = 2 * np.pi * mode_frequency_hz * 1e-6
    eta = ld_param(2 * np.pi * mode_frequency_hz)
    shape = Shape(loop_s * 1e6, ramp_fraction, min_det, max_det)
    parts = displacement_parts(N_FOCK, eta)
    guess = 2 * linear_force(shape) / eta

    def cost(scale):
        return bell_infidelity(gate_columns(shape, guess * scale, omega, parts, 1))

    result = minimize_scalar(cost, bounds=(0.97, 1.07), method="bounded", options=dict(xatol=1e-7))
    return dict(rabi_rad_per_us=float(guess * result.x), linear_rabi_rad_per_us=float(guess),
                bell_infidelity=float(result.fun), evaluations=int(result.nfev))


# ---------------------------------------------------------------------------------------------------------------
# Operating point of the blocks


def _expid_params(h5) -> Dict:
    p = json.loads(h5["expid"][()])["arguments"]["ndscan_params"]
    if isinstance(p, dict) and "__jsonclass__" in p:
        p = json.loads(base64.b64decode(p["__jsonclass__"][1][0]))
    elif isinstance(p, (str, bytes)):
        p = json.loads(p)
    return p


def _overrides(params: Dict) -> Dict:
    return {k.rsplit(".", 1)[-1]: v[0]["value"] for k, v in params.get("overrides", {}).items()}


@lru_cache(maxsize=None)
def operating_point() -> Dict:
    """Exposure-weighted loop time, force gap (RF pi time + ``FORCE_GAP_EXTRA_S``) and measured COM frequency of the
    blocks, their common ramp fraction and detuning limits, and the per-block settings used."""
    ops = operating_calibrations()["operating"]
    w = np.array([o["exposure"] for o in ops], float)
    w /= w.sum()
    shapes = set()
    for o in ops:
        with h5py.File(fetch_experiment(o["rid"]), "r") as h5:
            snap = json.loads(h5["datasets"]["ssb.waveform_snapshot"][()])
        shapes.add((float(o["ramp"]), float(snap["min_det"]), float(snap["max_det"])))
    if len(shapes) != 1:
        raise ValueError(f"Blocks ran with different gate shapes: {sorted(shapes)}")
    ramp, lo, hi = shapes.pop()
    return dict(loop_s=float(w @ [o["loop_s"] for o in ops]),
                gap_s=float(w @ [o["rf_pi_s"] + FORCE_GAP_EXTRA_S for o in ops]),
                mode_frequency_hz=float(w @ [o["mode_frequency_hz"] for o in ops]),
                ramp_fraction=ramp, min_det=lo, max_det=hi, blocks=len(ops),
                operating=[dict(rid=o["rid"], start=o["start"], exposure=o["exposure"]) for o in ops])


def gate_parameters() -> Dict:
    """Loop time (s), force gap (s), COM frequency (Hz), shape, calibrated Rabi rate (rad / us) and Lamb-Dicke
    parameter of the operating point."""
    op = operating_point()
    shape = (op["loop_s"], op["mode_frequency_hz"], op["ramp_fraction"], op["min_det"], op["max_det"])
    cal = calibrated_rabi(*shape)
    return dict(loop_s=op["loop_s"], gap_s=op["gap_s"], mode_frequency_hz=op["mode_frequency_hz"],
                ramp_fraction=op["ramp_fraction"], min_det=op["min_det"], max_det=op["max_det"],
                rabi_rad_per_us=cal["rabi_rad_per_us"], calibration=cal,
                eta=float(ld_param(2 * np.pi * op["mode_frequency_hz"])))


# ---------------------------------------------------------------------------------------------------------------
# Thermometry: online thermal fit stored in each SidebandThermometry run


def sideband_thermometry(rid: int) -> Dict:
    """Mode, delay before the probe, and the run's fitted mean occupation and error (``analysis_result``
    ``thermal_n_bar`` / ``thermal_n_bar_error``) of a two-ion, both-mode-cooled SidebandThermometry run."""
    with h5py.File(fetch_experiment(rid), "r") as h5:
        ov = _overrides(_expid_params(h5))
        ds = h5["datasets"]
        pre = f"ndscan.rid_{rid}.analysis_result."
        if ov.get("state_prep_mode") != "SB2" or ov.get("num_ions") != 2:
            raise ValueError(f"RID {rid}: require two-ion, both-mode-cooled thermometry")
        return dict(rid=rid, start=float(h5["start_time"][()]), mode=str(ov["mode"]).lower(),
                    delay_s=float(ov.get("delay_time", 0.0)), nbar=float(ds[pre + "thermal_n_bar"][()]),
                    error=float(ds[pre + "thermal_n_bar_error"][()]))


def com_heating() -> Dict:
    """COM occupation without delay and after the probe delay, and the heating rate (quanta / s) from the two."""
    base = sideband_thermometry(THERMOMETRY_RIDS["com"])
    late = sideband_thermometry(THERMOMETRY_RIDS["com_delayed"])
    if base["mode"] != "com" or late["mode"] != "com" or base["delay_s"] != 0 or late["delay_s"] <= 0:
        raise ValueError("Require COM thermometry without and with a delay")
    dt = late["delay_s"]
    return dict(base=base, delayed=late, delay_s=dt, rate=(late["nbar"] - base["nbar"]) / dt,
                rate_error=float(np.hypot(late["error"], base["error"]) / dt))


# ---------------------------------------------------------------------------------------------------------------
# Exact thermal propagation


@disk_cached()
def loop_branches(loop_s: float, mode_frequency_hz: float, ramp_fraction: float, min_det: float, max_det: float,
                  rabi: float, n: int = N_FOCK) -> Dict[int, np.ndarray]:
    """Two-loop final states (n x ``N_THERMAL``) of the lowest Fock states for M = -5..5 (all LD orders)."""
    omega = 2 * np.pi * mode_frequency_hz * 1e-6
    parts = displacement_parts(n, ld_param(2 * np.pi * mode_frequency_hz))
    shape = Shape(loop_s * 1e6, ramp_fraction, min_det, max_det)
    return gate_columns(shape, rabi, omega, parts, N_THERMAL)


def exact_gram(loops: Dict[int, np.ndarray], nbar: float) -> np.ndarray:
    """Motional Gram matrix of the spin channel for a thermal COM input truncated to ``N_THERMAL`` levels."""
    weights = (nbar / (1 + nbar)) ** np.arange(N_THERMAL) / (1 + nbar)
    weights /= weights.sum()
    branch = np.array([loops[m] for m in range(-5, 6)])
    # Remove numerical ODE norm drift from each pure branch.
    branch = branch / np.sqrt(np.sum(abs(branch) ** 2, axis=1))[:, None, :]
    gram = np.zeros((36, 36), complex)
    for i, p in enumerate(weights):
        a = branch[(M + 5).astype(int), :, i]
        gram += p * (a @ a.conj().T)
    return gram


def gate_branches() -> Dict[int, np.ndarray]:
    """``loop_branches`` at the operating point and calibrated Rabi rate."""
    g = gate_parameters()
    return loop_branches(g["loop_s"], g["mode_frequency_hz"], g["ramp_fraction"], g["min_det"], g["max_det"],
                         g["rabi_rad_per_us"])


def thermal_channel() -> Dict:
    """Exact all-LD two-loop error at the COM occupation and its one-sigma excursions, with the Bell-input raw
    error (``bell_raw``), the vacuum error, and numerical checks of the propagation."""
    th = sideband_thermometry(THERMOMETRY_RIDS["com"])
    loops = gate_branches()
    parts = []
    for occupation in (th["nbar"], max(0, th["nbar"] - th["error"]), th["nbar"] + th["error"]):
        gram = exact_gram(loops, occupation)
        rho = INITIAL[:, None] * gram * INITIAL.conj()[None, :]
        parts.append(dict(**metrics(gram), nbar=occupation,
                          bell_raw=float(1 - np.vdot(TARGET, rho @ TARGET).real)))
    checks = dict(max_norm_drift=float(max(np.max(abs(np.sum(abs(b) ** 2, axis=0) - 1)) for b in loops.values())),
                  max_last_four_fock_probability=float(max(np.max(np.sum(abs(b[-4:]) ** 2, axis=0))
                                                           for b in loops.values())))
    return dict(parts=parts, vacuum=metrics(exact_gram(loops, 0.0)), thermometry=th, numerical_checks=checks)


# ---------------------------------------------------------------------------------------------------------------
# Linear-force channels (first-order Lamb-Dicke)


def profile(loop_s, ramp_fraction, min_det, max_det, points=16001, counterrotating=False,
            mode_frequency_hz=None):
    """Times, amplitude, detuning phase, force normalisation (pi/2 gate phase) and normalised displacement
    alpha(t) of one loop; ``counterrotating`` adds the term at twice the mode frequency."""
    t = np.linspace(0, loop_s, points)
    if ramp_fraction == 0:
        a = np.ones(points)
        phase = -2 * np.pi * t / loop_s
    else:
        af, ff = build_oxsmooth_profiles(loop_s, ramp_fraction, max_det, min_det)
        a = np.array([af(x) for x in t])
        freq = np.array([ff(x) for x in t])
        phase = cumulative_trapezoid(-2 * np.pi * freq / loop_s, x=t, initial=0)
    v = -1j * a * np.exp(-1j * phase)
    if counterrotating:
        v += -1j * a * np.exp(2j * (2 * np.pi * mode_frequency_hz) * t + 1j * phase)
    alpha = cumulative_simpson(v.real, x=t, initial=0) + 1j * cumulative_simpson(v.imag, x=t, initial=0)
    area = simpson(np.imag(alpha.conj() * v), x=t)
    force = np.sqrt(np.pi / (4 * abs(area)))
    return t, a, phase, force, alpha * force


def _loop_shape(g: Dict) -> tuple:
    return g["loop_s"], g["ramp_fraction"], g["min_det"], g["max_det"]


def phase_window_samples(g: Dict, offsets: Callable, nbar: float = 0.0) -> np.ndarray:
    """Raw error, wrong-and-accepted and accepted probability for each beat-phase trajectory ``offsets(t)``
    (rows; rad) applied to both loops of the gate ``g`` (``gate_parameters``), linear LD Magnus expansion."""
    t, a, phase, force, _ = profile(*_loop_shape(g), 8001)
    dt = t[1] - t[0]
    drive = -force * a * np.exp(1j * phase)
    p0, p1 = offsets(t), offsets(t + g["loop_s"] + g["gap_s"])
    v0 = drive * np.exp(1j * p0)
    v1 = -drive * np.exp(1j * p1)
    inc0 = (v0[:, 1:] + v0[:, :-1]) * dt / 2
    alpha0 = np.c_[np.zeros(len(v0)), np.cumsum(inc0, axis=1)]
    th0 = np.sum(np.imag((alpha0[:, 1:] + alpha0[:, :-1]).conj() / 2 * inc0), axis=1)
    inc1 = (v1[:, 1:] + v1[:, :-1]) * dt / 2
    alpha1 = np.c_[alpha0[:, -1], alpha0[:, -1, None] + np.cumsum(inc1, axis=1)]
    theta = th0 + np.sum(np.imag((alpha1[:, 1:] + alpha1[:, :-1]).conj() / 2 * inc1), axis=1)
    # Trace out the final displacement with Gaussian phase quadrature; project the change in amplitude to
    # resolve residual errors well below 1e-12.
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    rotations = np.sqrt(2 * (1 + 2 * nbar)) * abs(alpha1[:, -1, None]) * nodes
    total = (theta[:, None, None] + np.pi / 2) * M ** 2 + rotations[:, :, None] * M
    changes = np.expm1(-1j * total)
    values = np.zeros((len(theta), 3))
    for state in SSS:
        target = IDEAL * state
        logical_target = target @ C.conj()
        delta = changes * target
        logical_delta = delta @ C.conj()
        raw = delta - (delta @ target.conj())[..., None] * target
        wrong = logical_delta - (logical_delta @ logical_target.conj())[..., None] * logical_target
        accepted = logical_target + logical_delta
        for index, amplitude in enumerate((raw, wrong, accepted)):
            values[:, index] += (abs(amplitude) ** 2).sum(axis=-1) @ weights
    return values / (len(SSS) * np.sqrt(np.pi))


def phase_metrics(g: Dict, offsets: Callable, weights, nbar: float = 0.0) -> Dict[str, float]:
    """Raw and detected error of a weighted ensemble of beat-phase trajectories."""
    raw, wrong, accepted = np.asarray(weights) @ phase_window_samples(g, offsets, nbar)
    return dict(raw=float(raw), detected=float(wrong / accepted))


def heating_channel() -> Dict:
    """Linear-force heating at the measured rate and its one-sigma excursions: Gram matrix
    exp(i pi dM^2 / 2 - rate * exposure * dM^2), exposure from both loops and the gap (counter-rotating force
    included)."""
    g = gate_parameters()
    heat = com_heating()
    t, _, _, _, alpha = profile(*_loop_shape(g), 16001, counterrotating=True,
                                mode_frequency_hz=g["mode_frequency_hz"])
    exposure = simpson(abs(alpha) ** 2 + abs(alpha[-1] - alpha) ** 2, x=t) + g["gap_s"] * abs(alpha[-1]) ** 2
    dm = M[:, None] - M[None, :]
    dq = M[:, None] ** 2 - M[None, :] ** 2
    rates = (heat["rate"], max(0, heat["rate"] - heat["rate_error"]), heat["rate"] + heat["rate_error"])
    return dict(parts=[metrics(np.exp(.5j * np.pi * dq - h * exposure * dm ** 2)) for h in rates],
                exposure_s=float(exposure), heating=heat)


# ---------------------------------------------------------------------------------------------------------------
# Mode-frequency precision from the MotionalCatContrastVsPulseTime scans


def _gaussian(x, A, c, s, b):
    return b + A * np.exp(-(x - c) ** 2 / (2 * s * s))


@disk_cached()
def mode_frequency_scans() -> List[Dict]:
    """Fitted centre and error (Hz) of every valid motional-frequency scan in data/raw with RID in
    ``MODE_SCAN_RIDS``: single-axis detuning scans with at least 7 points at a cat-state delay below 0.9 ms,
    Gaussian fit to the contrast (errors floored at 0.002); valid if the contrast spans more than 0.5, the reduced
    chi2 is below 4 and the centre error below 100 Hz."""
    records = []
    for path in sorted(RAW_DATA_DIR.glob("*-MotionalCatContrastVsPulseTime.h5")):
        rid = int(path.name.split("-")[0])
        if not MODE_SCAN_RIDS[0] <= rid <= MODE_SCAN_RIDS[1]:
            continue
        pre = f"ndscan.rid_{rid}.points."
        with h5py.File(path, "r") as h5:
            params = _expid_params(h5)
            ov = _overrides(params)
            axes = params.get("scan", {}).get("axes", [])
            if len(axes) != 1 or not axes[0]["fqn"].endswith(".detuning"):
                continue
            ds = h5["datasets"]
            x = np.asarray(ds[pre + "axis_0"][()], float)
            y = np.asarray(ds[pre + "channel__contrast"][()], float)
            e = np.maximum(np.asarray(ds[pre + "channel__contrast_err"][()], float), .002)
            start = float(h5["start_time"][()])
        if len(x) < 7 or ov["cat_state_delay"] >= .0009:
            continue
        try:
            v, cov = curve_fit(_gaussian, x, y, sigma=e, absolute_sigma=True, p0=[.8, 0, 1000, .1],
                               bounds=([0, min(x), 1, 0], [1, max(x), 5000, 1]), maxfev=10000)
        except (ValueError, RuntimeError):
            continue
        chi = float(np.sum(((y - _gaussian(x, *v)) / e) ** 2) / max(1, len(x) - 4))
        if np.ptp(y) > .5 and chi < 4 and np.sqrt(cov[1, 1]) < 100:
            records.append(dict(rid=rid, start=start, offset_hz=float(v[1]), error_hz=float(np.sqrt(cov[1, 1])),
                                chi2_red=chi))
    return records


def mode_precision(records: List[Dict], operating: List[Dict]) -> Dict:
    """Exposure-weighted RMS of the fit error of the latest valid scan before each block, and the sampling SEM of
    that RMS (blocks tied to one scan grouped)."""
    ordered = sorted(records, key=lambda row: row["start"])
    starts = [row["start"] for row in ordered]
    exposure = defaultdict(float)
    for block in operating:
        position = np.searchsorted(starts, block["start"], side="right") - 1
        if position < 0:
            raise ValueError(f"No mode scan before SSB block {block['rid']}")
        exposure[ordered[position]["rid"]] += block["exposure"]
    by_rid = {row["rid"]: row for row in ordered}
    weights = np.array(list(exposure.values()))
    weights /= weights.sum()
    variances = np.array([by_rid[rid]["error_hz"] ** 2 for rid in exposure])
    variance = weights @ variances
    sigma = float(np.sqrt(variance))
    n = len(variances)
    sem = float(np.sqrt(n / (n - 1) * np.sum((weights * (variances - variance)) ** 2)) / (2 * sigma))
    return dict(sigma_hz=sigma, sigma_error_hz=sem, matched_blocks=len(operating), unique_scans=n,
                valid_scans=len(records), matched_rids=sorted(exposure))


def mode_drift_channel() -> Dict:
    """Static Gaussian COM-frequency offsets with the scan precision and its one-sigma excursions (20-point
    Gauss-Hermite quadrature), at the COM occupation."""
    g = gate_parameters()
    precision = mode_precision(mode_frequency_scans(), operating_point()["operating"])
    nbar = sideband_thermometry(THERMOMETRY_RIDS["com"])["nbar"]
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    s, ds = precision["sigma_hz"], precision["sigma_error_hz"]
    parts = []
    for sigma in (s, max(0.0, s - ds), s + ds):
        offsets = np.sqrt(2) * sigma * nodes
        parts.append(phase_metrics(g, lambda t: 2 * np.pi * offsets[:, None] * t, weights / np.sqrt(np.pi), nbar))
    return dict(parts=parts, precision=precision)


# ---------------------------------------------------------------------------------------------------------------
# Beam-path vibration


def _vibration_samples(g: Dict, nbar: float) -> tuple:
    names = [p.rsplit("/", 1)[-1] for p in DISPLACEMENT_FILES]
    records = {name: load_displacement(DISPLACEMENT_DIR / name) for name in names}
    rng = np.random.default_rng(VIBRATION_SEED)
    windows = []
    for name in rng.choice(names, VIBRATION_WINDOWS):
        times = records[name][0]
        windows.append((name, float(rng.uniform(times[0], times[-1] - 2 * g["loop_s"] - g["gap_s"]))))

    def phase(times):
        return 2 * np.pi / DEFAULT_WAVELENGTH_M * np.array([records[name][2](start + times)
                                                            for name, start in windows])

    return phase_window_samples(g, phase, nbar), len(names)


@disk_cached(*DISPLACEMENT_FILES)
def vibration_channel() -> Dict:
    """Mean error over ``VIBRATION_WINDOWS`` gate windows drawn uniformly from the interferometer records, with the
    window-sampling SEM (the detected SEM keeps the covariance of wrong and accepted probabilities)."""
    g = gate_parameters()
    nbar = sideband_thermometry(THERMOMETRY_RIDS["com"])["nbar"]
    samples, n_records = _vibration_samples(g, nbar)
    raw, wrong, accepted = samples.T
    detected = wrong.mean() / accepted.mean()
    value = dict(raw=float(raw.mean()), detected=float(detected))
    sem = dict(raw=float(raw.std(ddof=1) / np.sqrt(len(raw))),
               detected=float((wrong - detected * accepted).std(ddof=1) / (np.sqrt(len(raw)) * accepted.mean())))
    parts = [value, {k: max(0.0, v - sem[k]) for k, v in value.items()}, {k: v + sem[k] for k, v in value.items()}]
    return dict(parts=parts, sem=sem, windows=len(raw), records=n_records)


# ---------------------------------------------------------------------------------------------------------------
# Spectator (axial stretch) mode


def spectator_channel() -> Dict:
    """Debye-Waller noise of the stretch mode on the COM gate at the stretch occupation and its excursions, one
    mean-phase calibration held fixed; stretch Lamb-Dicke parameter at sqrt(3) times the operating COM
    frequency."""
    th = sideband_thermometry(THERMOMETRY_RIDS["stretch"])
    if th["mode"] != "stretch" or th["delay_s"] != 0:
        raise ValueError("Require stretch thermometry without delay")
    eta_squared = spectator_eta_squared()["stretch"] * COM_FREQUENCY_HZ / operating_point()["mode_frequency_hz"]
    nominal = thermal_spectator_errors(th["nbar"], eta_squared)
    scale = nominal["force_scale_relative_to_vacuum"]
    parts = [thermal_spectator_errors(n, eta_squared, force_scale=scale)["metrics"]
             for n in (th["nbar"], max(0, th["nbar"] - th["error"]), th["nbar"] + th["error"])]
    return dict(parts=[dict(raw=p["raw"], detected=p["error_detected"]) for p in parts], thermometry=th,
                eta_squared=eta_squared)
