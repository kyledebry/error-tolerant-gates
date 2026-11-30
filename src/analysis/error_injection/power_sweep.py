"""Logical Bell fidelity vs a static Raman beam-1 power error, with and without QEC recovery.

Sweep of 2026-10-30 (ARTIQ ``LogicalGateQEC``, binary power noise): before every shot the beam-1
servo setpoint is scaled by 1 +- delta (random sign, ``power_binary``) and relocked for 300 us, so each gate runs at a static power error. Its
dominant effect is an extra single-ion J_z^2 light shift. The recovery (order U,P,U,P, no SWAP)
is interleaved on/off. Erasure detection off: "raw" (recovery off) and "corrected" (recovery
on); erasure detection on, recovery off: "detected" (accepted shots).

Every shot's setpoint factors and outcome (0/1/2 bright ions, 3 erased) are archived in
``power_noise.shots``. Shots are split by the sign of their setpoint change and only power
increases are kept (delta >= 0); the baseline delta = 1e-6 (same relock path) keeps both signs.
The NDScan point channels are not used: on recovery-on points that ndscan retried after an RTIO
underflow they also count the aborted attempt's shots (non-integer counts), whereas the shot
table holds only the completed attempt. RID 117874 has no two-bright outcome after shot 8579
(of 16800; population points then give P_2 = 0): one ion stopped fluorescing, so its remaining
shots are dropped.

Estimator (all three treatments). The fringe phase drifts by a few hundredths of a turn between
runs over the day, so pooling every run's parity at a common phase loses contrast. Within a run
all scan points (every delta, recovery setting and analysis phase) are shuffled in time, so one
joint likelihood per treatment covers every delta: multinomial (0, 1, 2 bright) population counts
pooled over runs, and binomial even-parity counts per (delta, run, analysis phase) with
  parity = C + A cos 2 pi (phase - x0(delta) - z(run)),
free P_0, P_2, A, x0, C per delta and a phase offset z per run shared by all deltas. Then
F = (P_0 + P_2 + A)/2. Erased shots are excluded (detected: accepted shots only). Detected
fits also impose the Bell-state coherence bound A <= 2 sqrt(P_0 P_2) (as the direct Bell-state
MLE); raw and corrected only |C| + A <= 1, since their readout includes erased ions. Intervals:
68.27% percentiles of a parametric bootstrap that refits simulated data of every run; its mean
shift measures the estimator bias (nuisance phases). The common-phase fit (z = 0) is reported
as a likelihood-ratio test of the drift.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy.optimize import minimize

from src.data.disk_cache import disk_cached
from src.analysis.error_injection.qec_runs import PREFIX
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

FIGURE_ID = "main.fig_logical_entangling_gate"

# erasure detection -> RIDs: every clean block of 2026-10-30. Excluded:
# 117930 (preempted by another experiment, 3700 shots) and 118009 (recovery stale after a D5/2
# Zeeman frequency change). Detection-off blocks span three recovery calibrations.
DATA_RIDS = {False: (117868, 117871, 117873, 117881, 117977, 117981, 118025),
             True: (117869, 117872, 117874, 117882, 117934, 117937, 117978, 117984,
                    117988, 117991, 117993)}
BASELINE = 1e-6
# A run is cut after its last two-bright shot if more shots follow (one ion went dark).
DARK_ION_SHOTS = 500
TREATMENTS = {"raw": (False, 0), "corrected": (False, 1), "detected": (True, 0)}
_EPS = 1e-12
_UNIT = (1e-9, 1 - 1e-9)


@dataclass
class DriftCounts:
    """One treatment's counts: populations pooled per delta, parity per (delta, run, analysis phase)."""

    population: np.ndarray  # [delta, (0, 1, 2) bright]
    delta_index: np.ndarray
    run_index: np.ndarray
    phase: np.ndarray
    k_even: np.ndarray
    n_parity: np.ndarray
    n_runs: int


@dataclass
class DriftFit:
    """Joint MLE over every delta of one treatment with a free fringe phase per run."""

    fidelity: np.ndarray
    err_minus: np.ndarray
    err_plus: np.ndarray
    p_pop: np.ndarray
    amplitude: np.ndarray
    offset: np.ndarray
    fringe_phase: np.ndarray
    run_phase: np.ndarray
    bootstrap_bias: np.ndarray
    fidelity_common_phase: np.ndarray
    nll: float
    nll_common_phase: float
    coherence_bound: bool
    n_boot: int


@dataclass
class PowerSweepResult:
    """Bell fidelities vs signed beam-1 setpoint change delta >= 0 (fraction)."""

    delta: np.ndarray
    fidelity: Dict[str, np.ndarray]
    fidelity_err_minus: Dict[str, np.ndarray]
    fidelity_err_plus: Dict[str, np.ndarray]
    shots: Dict[str, np.ndarray]
    detected_erasure: np.ndarray
    fits: Dict[str, DriftFit]

    def fidelity_yerr(self, treatment: str, *, infidelity: bool = False) -> np.ndarray:
        lower, upper = self.fidelity_err_minus[treatment], self.fidelity_err_plus[treatment]
        return np.array([upper, lower] if infidelity else [lower, upper])


def load_shots(run: NDScanRun) -> np.ndarray:
    """Rows [power_noise, recovery_on, analysis_phase, detect, shot, factor 0, factor 1, outcome]."""
    with h5py.File(run.file_path, "r") as f:
        shots = np.asarray(f["datasets/power_noise.shots"][()], dtype=float)
    if np.any(shots[:, 3] != run.params[PREFIX + "detect_erasures"]) or np.any(shots[:, 5] != 1):
        raise ValueError(f"RID {run.rid}: shot table does not match a beam-1-only sweep")
    if np.any(shots[:, 7] < 0):
        raise ValueError(f"RID {run.rid}: shots without a recorded outcome")
    last = np.flatnonzero(shots[:, 7] == 2)[-1] + 1
    return shots[:last] if len(shots) - last > DARK_ION_SHOTS else shots


def signed_counts(shots: np.ndarray, delta: float, recovery: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outcome counts (0, 1, 2, erased) at signed setpoint change delta, population points and per phase."""
    noise, rec, phase, _, _, _, factor, out = shots.T
    keep = np.isclose(noise, abs(delta)) & (rec == recovery)
    if abs(delta) > BASELINE:
        keep &= (factor > 1) == (delta > 0)

    def tally(mask):
        return np.array([np.sum(mask & (out == o)) for o in range(4)])

    phases = np.unique(phase[keep & (phase >= 0)])
    return tally(keep & (phase < 0)), phases, np.array([tally(keep & (phase == x)) for x in phases])


def drift_counts(run_shots: Sequence[np.ndarray], delta: np.ndarray, recovery: int) -> DriftCounts:
    """Non-erased counts of every run at each signed setpoint change in `delta`."""
    population = np.zeros((len(delta), 3))
    rows = []
    for i, d in enumerate(delta):
        for r, shots in enumerate(run_shots):
            pop, phases, parity = signed_counts(shots, d, recovery)
            population[i] += pop[:3]
            rows += [(i, r, x, c[0] + c[2], c[:3].sum()) for x, c in zip(phases, parity) if c[:3].sum()]
    i, r, x, k, n = np.array(rows, dtype=float).T
    return DriftCounts(population, i.astype(int), r.astype(int), x, k, n, len(run_shots))


def aligned_parity_points(counts: DriftCounts, fit: DriftFit, index: int):
    """Pool one delta's four phase settings after removing fitted phase offsets.

    Bin on the nearest quarter turn, retaining the shot-weighted circular mean
    phase of each bin. These display points do not enter the joint likelihood.
    Intervals are one-sigma Wilson binomial intervals transformed to parity.
    """
    keep = counts.delta_index == index
    phase = counts.phase[keep] - fit.run_phase[counts.run_index[keep]] - fit.fringe_phase[index]
    bins = np.floor(4 * phase + .5).astype(int) % 4
    k, n = counts.k_even[keep], counts.n_parity[keep]
    points = []
    for b in np.unique(bins):
        selected = bins == b
        center = b / 4
        unwrapped = center + (phase[selected] - center + .5) % 1 - .5
        x = np.average(unwrapped, weights=n[selected])
        total, even = n[selected].sum(), k[selected].sum()
        p = even / total
        mid = (p + .5 / total) / (1 + 1 / total)
        half = np.sqrt(p * (1 - p) / total + .25 / total**2) / (1 + 1 / total)
        points.append((2 * np.pi * x, 2 * p - 1,
                       2 * max(0., p - mid + half), 2 * max(0., mid + half - p), total))
    return np.array(points).T


def _unpack(u: np.ndarray, n_delta: int, bound: bool):
    s, q, a, x0, c = u[:5 * n_delta].reshape(n_delta, 5).T
    root = np.sqrt(q * (1 - q))
    cap = 1 - np.abs(c)
    coherent = bound & (2 * s * root < cap)
    return s, q, a, x0, c, root, np.where(coherent, 2 * s * root, cap), coherent, np.r_[0.0, u[5 * n_delta:]]


def _nll(u: np.ndarray, d: DriftCounts, bound: bool) -> Tuple[float, np.ndarray]:
    """Negative log likelihood and its gradient in (s, q, a, x0, C) per delta and z per run > 0."""
    n_delta = len(d.population)
    s, q, a, x0, c, root, m, coherent, z = _unpack(u, n_delta, bound)
    k0, k1, k2 = d.population.T
    i, r = d.delta_index, d.run_index
    amp = a * m
    angle = 2 * np.pi * (d.phase - x0[i] - z[r])
    cos, sin = np.cos(angle), np.sin(angle)
    pe = np.clip(0.5 * (1 + c[i] + amp[i] * cos), _EPS, 1 - _EPS)
    nll = -(np.sum(k0 * np.log(s * q) + k1 * np.log(1 - s) + k2 * np.log(s * (1 - q)))
            + np.sum(d.k_even * np.log(pe) + (d.n_parity - d.k_even) * np.log1p(-pe)))

    g = 0.5 * ((d.n_parity - d.k_even) / (1 - pe) - d.k_even / pe)  # d nll / d parity
    d_amp = np.bincount(i, g * cos, n_delta)
    d_m = a * d_amp
    d_phase = 2 * np.pi * g * amp[i] * sin
    grad = np.column_stack([
        k1 / (1 - s) - (k0 + k2) / s + np.where(coherent, 2 * root * d_m, 0.0),
        k2 / (1 - q) - k0 / q + np.where(coherent, s * (1 - 2 * q) / root * d_m, 0.0),
        m * d_amp,
        np.bincount(i, d_phase, n_delta),
        np.bincount(i, g, n_delta) - np.where(coherent, 0.0, np.sign(c)) * d_m,
    ]).ravel()
    return float(nll), np.r_[grad, np.bincount(r, d_phase, d.n_runs)[1:]]


def _start(d: DriftCounts, bound: bool) -> np.ndarray:
    """Per-delta starting values from the populations and an unweighted fringe fit; z = 0."""
    u = []
    for i, (k0, k1, k2) in enumerate(d.population):
        s = np.clip(1 - k1 / (k0 + k1 + k2), *_UNIT)
        q = np.clip(k0 / max(k0 + k2, 1), *_UNIT)
        sel = d.delta_index == i
        x = 2 * np.pi * d.phase[sel]
        (ca, sb, c), *_ = np.linalg.lstsq(np.column_stack([np.cos(x), np.sin(x), np.ones_like(x)]),
                                          2 * d.k_even[sel] / d.n_parity[sel] - 1, rcond=None)
        c = float(np.clip(c, -0.1, 0.1))
        m = min(2 * s * np.sqrt(q * (1 - q)), 1 - abs(c)) if bound else 1 - abs(c)
        u += [s, q, min(np.hypot(ca, sb) / m, 0.999), np.arctan2(sb, ca) / (2 * np.pi), c]
    return np.r_[u, np.zeros(d.n_runs - 1)]


def _fit(d: DriftCounts, bound: bool, starts: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    bounds = [_UNIT, _UNIT, (0.0, 1.0), (None, None), (-0.5, 0.5)] * len(d.population) \
        + [(None, None)] * (d.n_runs - 1)
    best = None
    for u0 in starts:
        res = minimize(_nll, u0, args=(d, bound), jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


def _physical(u: np.ndarray, n_delta: int, bound: bool) -> Tuple[np.ndarray, ...]:
    """(P_0 + P_2, A, x0, C, z) of a parameter vector."""
    s, _, a, x0, c, _, m, _, z = _unpack(u, n_delta, bound)
    return s, a * m, x0, c, z


def _simulate(u: np.ndarray, d: DriftCounts, bound: bool, rng: np.random.Generator) -> DriftCounts:
    s, q, a, x0, c, _, m, _, z = _unpack(u, len(d.population), bound)
    probs = np.column_stack([s * q, 1 - s, s * (1 - q)])
    population = np.array([rng.multinomial(int(round(n)), p / p.sum())
                           for n, p in zip(d.population.sum(axis=1), probs)])
    i = d.delta_index
    pe = np.clip(0.5 * (1 + c[i] + a[i] * m[i] * np.cos(2 * np.pi * (d.phase - x0[i] - z[d.run_index]))), 0, 1)
    n = np.round(d.n_parity)
    return replace(d, population=population, n_parity=n, k_even=rng.binomial(n.astype(int), pe).astype(float))


def fit_phase_drift(d: DriftCounts, *, bound: bool, n_boot: int = 1000, seed: Optional[int] = 42) -> DriftFit:
    """Joint MLE with per-run fringe phases, its parametric bootstrap and the common-phase fit."""
    n_delta = len(d.population)
    common = replace(d, run_index=np.zeros_like(d.run_index), n_runs=1)
    u_common, nll_common = _fit(common, bound, [_start(common, bound)])
    u, nll = _fit(d, bound, [_start(d, bound), np.r_[u_common, np.zeros(d.n_runs - 1)]])

    def fidelity(v):
        p_pop, amp, *_ = _physical(v, n_delta, bound)
        return (p_pop + amp) / 2

    f_hat = fidelity(u)
    rng = np.random.default_rng(seed)
    boot = np.array([fidelity(_fit(_simulate(u, d, bound, rng), bound, [u])[0]) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [15.865, 84.135], axis=0)
    p_pop, amp, x0, c, z = _physical(u, n_delta, bound)
    return DriftFit(
        fidelity=f_hat, err_minus=np.maximum(f_hat - lo, 0.0), err_plus=np.maximum(hi - f_hat, 0.0),
        p_pop=p_pop, amplitude=amp, offset=c, fringe_phase=x0 + z.mean(), run_phase=z - z.mean(),
        bootstrap_bias=boot.mean(axis=0) - f_hat, fidelity_common_phase=fidelity(u_common),
        nll=nll, nll_common_phase=nll_common, coherence_bound=bound, n_boot=n_boot)


@disk_cached()
def analyze_power_sweep(figure_id: Optional[str] = FIGURE_ID, *, n_boot: int = 1000,
                        seed: Optional[int] = 42) -> PowerSweepResult:
    runs = {detect: [load_experiment(rid, figure_id=figure_id) for rid in rids]
            for detect, rids in DATA_RIDS.items()}
    shots = {detect: [load_shots(run) for run in rs] for detect, rs in runs.items()}
    pulse_times = {float(run.params[PREFIX + "pulse_time"]) for rs in runs.values() for run in rs}
    if len(pulse_times) != 1:
        raise ValueError(f"Sweep runs use different pulse times: {sorted(pulse_times)}")
    pooled = {detect: np.concatenate(s) for detect, s in shots.items()}
    delta = np.unique(pooled[False][:, 0])
    if not np.array_equal(delta, np.unique(pooled[True][:, 0])):
        raise ValueError("Detection-on and -off runs use different power errors")

    fid, minus, plus, kept = ({k: np.empty(len(delta)) for k in TREATMENTS} for _ in range(4))
    erasure = np.empty(len(delta))
    fits: Dict[str, DriftFit] = {}
    for t, (name, (detect, rec)) in enumerate(TREATMENTS.items()):
        fit = fit_phase_drift(drift_counts(shots[detect], delta, rec), bound=detect, n_boot=n_boot,
                              seed=None if seed is None else seed + t)
        fits[name] = fit
        fid[name], minus[name], plus[name] = fit.fidelity, fit.err_minus, fit.err_plus
        for i, d in enumerate(delta):
            pop, _, par = signed_counts(pooled[detect], d, rec)
            kept[name][i] = pop.sum() + par.sum()
            if detect:
                erasure[i] = (pop[3] + par[:, 3].sum()) / kept[name][i]
    delta = np.where(delta > BASELINE, delta, 0.0)
    return PowerSweepResult(delta, fid, minus, plus, kept, erasure, fits)
