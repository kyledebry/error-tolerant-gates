"""Tune-up scans of the entangling gate: count pooling, joint qubit fit, logical gate time.

The LogicalQubitGate scans repeat each scan point several times. Each repeat reports
fractions over ``trials`` shots; erasure is a fraction of all shots and the bright-ion
populations P_0, P_1, P_2 are fractions of the shots that passed error detection.
``src.data.pooling.pool_counts`` converts every repeat back to integer counts, sums them
per scan point and returns binomial errors of the pooled fraction. All fits here use pooled data.

Physical-qubit tune-up (logical_gate=False, qubit pair |±m⟩, Δm = 2|m|). With detuning
scaled as 1/t, the geometric phase grows as t², and for the pair |±m⟩ as Δm²:
    phase_m(u) = κ Δm² u² + φ_m,   u = t / t_scale.
Populations follow the experiment's model (``NDScan/logical_qubit_gate._gate_populations``):
    P0 = b0 + D (c0 + a0 cos²(phase/2) − b0),  P2 = b2 + D (c2 + a2 sin²(phase/2) − b2),
    D = exp(−γ max(u, u_min)²),
with u_min the reliable-duration floor (shorter gates play 15 µs at reduced power).
The joint fit shares κ over all shells; each shell keeps its own offset φ_m, contrast and
decay. The gate time is where κ u² = π/2 (JzJz angle π/2 per loop pair), i.e. the
P0 = P2 crossing at phase (Δm² + 2)π/2 when φ_m = π.

Logical tune-up (logical_gate=True): port of ``fit_logical_gate_pulse_time``. θ = (π/2)(t/t_g)²
and the ideal conditioned populations and erasure of exp(−iθ(Jz1+Jz2)²) on |−5/2_x⟩|−5/2_x⟩,
each scaled between fitted limits.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import curve_fit

from src.data.pooling import PooledChannel, pool_counts  # noqa: F401 (re-exported)
from src.data.ndscan_parser import NDScanRun

PREFIX = "logical_qubit_gate.LogicalQubitGate."
GATE_RELIABLE_MIN_TIME = 15e-6


# ---------------------------------------------------------------------------
# Joint physical-qubit fit
# ---------------------------------------------------------------------------
def _qubit_populations(u, kappa, dm, phi, a0, c0, a2, c2, gamma, b0, b2, u_min):
    half = 0.5 * (kappa * dm**2 * u**2 + phi)
    decay = np.exp(-gamma * np.where(u > 0, np.maximum(u, u_min), 0.0) ** 2)
    return (b0 + decay * (c0 + a0 * np.cos(half) ** 2 - b0),
            b2 + decay * (c2 + a2 * np.sin(half) ** 2 - b2))


@dataclass
class JointQubitFit:
    t_scale: float
    kappa: float
    kappa_err: float
    gate_time: float
    gate_time_err: float
    shell_params: Dict[float, np.ndarray]      # |m| -> (phi, a0, c0, a2, c2, gamma, b0, b2)
    shell_phi_err: Dict[float, float]
    reduced_chi2: float
    u_min: float
    pooled: Dict[float, Dict[str, PooledChannel]] = field(repr=False, default_factory=dict)

    def populations(self, m: float, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return _qubit_populations(np.asarray(t) / self.t_scale, self.kappa, 2 * m,
                                  *self.shell_params[m], u_min=self.u_min)


def fit_joint_qubit_tuneup(runs: Dict[float, NDScanRun]) -> JointQubitFit:
    """Joint fit of P0/P2 versus loop duration for the qubits |±m⟩ (keys |m|)."""
    shells = sorted(runs)
    pooled = {m: {ch: pool_counts(runs[m], ch) for ch in ("P_0", "P_1", "P_2")} for m in shells}
    t_scale = max(float(pooled[m]["P_0"].x.max()) for m in shells)
    u_min = GATE_RELIABLE_MIN_TIME / t_scale
    data = []
    for m in shells:
        p0, p2 = pooled[m]["P_0"], pooled[m]["P_2"]
        ok = (p0.n > 0) & np.isfinite(p0.p) & np.isfinite(p2.p)
        data.append((m, p0.x[ok] / t_scale, p0.p[ok], p0.err[ok], p2.p[ok], p2.err[ok]))
    y = np.concatenate([np.concatenate([d[2], d[4]]) for d in data])
    s = np.concatenate([np.concatenate([d[3], d[5]]) for d in data])

    def model(_, kappa, *rest):
        out = []
        for i, (m, u, *_r) in enumerate(data):
            q0, q2 = _qubit_populations(u, kappa, 2 * m, *rest[8 * i:8 * i + 8], u_min=u_min)
            out += [q0, q2]
        return np.concatenate(out)

    # Coarse κ grid with ideal contrast and φ = π, then a full joint least-squares fit.
    du = min(np.min(np.diff(d[1])) for d in data)
    kappas = np.linspace(0.05, np.pi / (2 * du * 25), 4000)
    shell0 = [np.pi, 0.95, 0.02, 0.95, 0.02, 0.05, 0.5, 0.5]
    chi = [np.sum(((model(None, k, *(shell0 * len(data))) - y) / s) ** 2) for k in kappas]
    k0 = kappas[int(np.argmin(chi))]
    lower = [0.0] + [-np.inf, 0, 0, 0, 0, 0, 0, 0] * len(data)
    upper = [np.inf] + [np.inf, 1, 1, 1, 1, np.inf, 1, 1] * len(data)
    popt, pcov = curve_fit(model, None, y, p0=[k0] + shell0 * len(data), sigma=s,
                           absolute_sigma=True, bounds=(lower, upper), maxfev=40000)
    chi2 = float(np.sum(((model(None, *popt) - y) / s) ** 2))
    red = chi2 / max(len(y) - len(popt), 1)
    pcov = pcov * max(1.0, red)
    kappa, kappa_err = float(popt[0]), float(np.sqrt(pcov[0, 0]))
    t_g = t_scale * np.sqrt(np.pi / (2 * kappa))
    t_g_err = 0.5 * t_g * kappa_err / kappa
    params = {m: np.array(popt[1 + 8 * i:9 + 8 * i]) for i, m in enumerate(shells)}
    for m in shells:  # report φ_m on (−π, π] around π
        params[m][0] = (params[m][0] - np.pi + np.pi) % (2 * np.pi) - np.pi + np.pi
    phi_err = {m: float(np.sqrt(pcov[1 + 8 * i, 1 + 8 * i])) for i, m in enumerate(shells)}
    return JointQubitFit(t_scale, kappa, kappa_err, float(t_g), float(t_g_err), params,
                         phi_err, red, u_min, pooled)


# ---------------------------------------------------------------------------
# Logical gate-time fit
# ---------------------------------------------------------------------------
def logical_gate_ideal(theta):
    """Ideal (P_both_bright, P_both_dark, erasure) of exp(−iθ(Jz1+Jz2)²) on |−5/2_x, −5/2_x⟩."""
    theta = np.asarray(theta, dtype=float)
    even = (252 + 240 * np.exp(-4j * theta) + 20 * np.exp(-16j * theta)) / 1024
    odd = np.exp(-1j * theta) * (420 + 90 * np.exp(-8j * theta) + 2 * np.exp(-24j * theta)) / 1024
    accepted = 2 * (np.abs(even) ** 2 + np.abs(odd) ** 2)
    return np.abs(even + odd) ** 2 / accepted, np.abs(even - odd) ** 2 / accepted, 1 - accepted


def _logical_model(u, g, lo0, hi0, lo2, hi2, background, scale):
    p2, p0, erasure = logical_gate_ideal(0.5 * np.pi * (u / g) ** 2)
    return lo0 + (hi0 - lo0) * p0, lo2 + (hi2 - lo2) * p2, background + scale * erasure


@dataclass
class LogicalTimeFit:
    t_scale: float
    params: np.ndarray
    gate_time: float
    gate_time_err: float
    erasure_at_gate: float
    erasure_at_gate_err: float
    reduced_chi2: float
    pooled: Dict[str, PooledChannel] = field(repr=False, default_factory=dict)

    def curves(self, t: np.ndarray):
        return _logical_model(np.asarray(t) / self.t_scale, *self.params)


def splice_pooled(coarse: Dict[str, PooledChannel], fine: Dict[str, PooledChannel]) -> Dict[str, PooledChannel]:
    """Replace the coarse points inside the fine scan's span by the fine scan's points."""
    lo, hi = fine["Erasure"].x.min(), fine["Erasure"].x.max()
    out = {}
    for ch, c in coarse.items():
        f = fine[ch]
        keep = (c.x < lo) | (c.x > hi)
        cat = {name: np.concatenate([getattr(c, name)[keep], getattr(f, name)])
               for name in ("x", "k", "n", "p", "err")}
        order = np.argsort(cat["x"])
        out[ch] = PooledChannel(**{name: v[order] for name, v in cat.items()})
    return out


def fit_logical_gate_time(run: NDScanRun) -> LogicalTimeFit:
    """Fit pooled P0, P2 and erasure versus loop duration to the ideal logical gate."""
    return fit_logical_gate_time_pooled({ch: pool_counts(run, ch) for ch in ("P_0", "P_1", "P_2", "Erasure")})


def fit_logical_gate_time_pooled(pooled: Dict[str, PooledChannel]) -> LogicalTimeFit:
    """``fit_logical_gate_time`` on already pooled channels (P_0, P_1, P_2, Erasure)."""
    x = pooled["Erasure"].x
    keep = (x >= GATE_RELIABLE_MIN_TIME * (1 - 1e-9)) & (pooled["P_0"].n > 0)  # 15 µs is stored as 14.999...
    t_scale = float(x[keep].max())
    u = x[keep] / t_scale
    ys = [pooled[c].p[keep] for c in ("P_0", "P_2", "Erasure")]
    ss = [pooled[c].err[keep] for c in ("P_0", "P_2", "Erasure")]
    y, s = np.concatenate(ys), np.concatenate(ss)

    best = None
    for g in np.linspace(u.min(), u.max(), 401):  # linear in all but g: grid g, solve the rest
        p2i, p0i, ei = logical_gate_ideal(0.5 * np.pi * (u / g) ** 2)
        guess, chi2 = [g], 0.0
        for yi, si, design in ((ys[0], ss[0], np.column_stack([1 - p0i, p0i])),
                               (ys[1], ss[1], np.column_stack([1 - p2i, p2i])),
                               (ys[2], ss[2], np.column_stack([np.ones_like(ei), ei]))):
            coef, *_ = np.linalg.lstsq(design / si[:, None], yi / si, rcond=None)
            chi2 += np.sum(((design @ coef - yi) / si) ** 2)
            guess += list(coef)
        if best is None or chi2 < best[0]:
            best = (chi2, guess)
    lower, upper = [0, 0, 0, 0, 0, 0, 0], [np.inf, 1, 1, 1, 1, 1, 2]
    p_init = np.clip(best[1], np.add(lower, 1e-6), np.subtract(upper, 1e-6))
    popt, pcov = curve_fit(lambda _, *p: np.concatenate(_logical_model(u, *p)), None, y,
                           p0=p_init, sigma=s, absolute_sigma=True, bounds=(lower, upper))
    chi2 = float(np.sum((np.concatenate(_logical_model(u, *popt)) - y) ** 2 / s**2))
    red = chi2 / max(len(y) - len(popt), 1)
    pcov = pcov * max(1.0, red)
    e_gate = popt[5] + popt[6] * float(logical_gate_ideal(0.5 * np.pi)[2])
    grad = np.zeros(len(popt))
    grad[5], grad[6] = 1.0, float(logical_gate_ideal(0.5 * np.pi)[2])
    return LogicalTimeFit(t_scale, popt, float(popt[0] * t_scale), float(np.sqrt(pcov[0, 0]) * t_scale),
                          float(e_gate), float(np.sqrt(grad @ pcov @ grad)), red, pooled)
