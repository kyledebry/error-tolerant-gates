"""Joint maximum-likelihood estimate of the error-detected logical Bell-state fidelity.

``fit_direct_logical_gate_fidelity`` fits LogicalQubitGate/LogicalGateQEC acquisitions with erasure detection:
populations measured directly at the parity scan's pulse time (e.g. LogicalGateQEC RID 112971 with parity RIDs
112965/112968) and parity-analysis-phase scans at that pulse time. Repeats at the same scan value are pooled into
one point, and parity runs with identical settings are pooled per phase. The accepted (P0, P1, P2) are free
multinomial parameters; the parity scan contributes binomial even/odd counts on accepted shots with

    parity(x) = C + A cos(2 pi (x - x0)).

Physicality couples the datasets: P1 >= 0, |C| + A <= 1, and the Bell coherence obeys A <= 2 sqrt(P0 P2).

Fidelity F = (P0 + P2 + A) / 2. Uncertainties are percentiles of a parametric bootstrap from the fitted model
(counting statistics only).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from src.analysis.single_qubit.clifford_rb import binom_onesided
from src.data.disk_cache import disk_cached
from src.analysis.benchmarking.parity import ParityFitResult
from src.data.ndscan_parser import NDScanRun

_EPS = 1e-12


def _prefix(run: NDScanRun) -> str:
    """Fragment prefix, e.g. 'logical_qubit_gate.LogicalQubitGate.' or 'logical_gate_qec.LogicalGateQEC.'."""
    for key in run.params:
        if key.endswith(".logical_gate"):
            return key[: -len("logical_gate")]
    raise ValueError(f"RID {run.rid} is not a logical-gate experiment")


def _pooled_counts(runs: Sequence[NDScanRun], axis: str,
                   masks: Optional[Sequence[np.ndarray]] = None) -> Tuple[np.ndarray, ...]:
    """(x, k0, k1, k2, erased, trials) summed over repeats and runs at each scan value.

    ``axis`` is the parameter name without fragment prefix. P_i are accepted fractions and
    Erasure uses all trials (ARTIQ ErasureSPAM).
    """
    columns = []
    if masks is None:
        masks = [np.ones(len(run.channels["P_0"]), dtype=bool) for run in runs]
    if len(masks) != len(runs):
        raise ValueError("Require one selection mask per run")
    for run, mask in zip(runs, masks):
        prefix = _prefix(run)
        trials = int(run.params[prefix + "trials"])
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != np.asarray(run.channels["P_0"]).shape:
            raise ValueError(f"RID {run.rid}: selection mask shape does not match observations")
        erasure = np.asarray(run.channels["Erasure"], dtype=float)[mask]
        k_erased = np.round(erasure * trials)
        n_acc = trials - k_erased
        counts = [np.asarray(run.channels[c], dtype=float)[mask] * n_acc for c in ("P_0", "P_1", "P_2")]
        if any(np.any(np.abs(k - np.round(k)) > 1e-6) for k in counts):
            raise ValueError(f"RID {run.rid}: channels are not integer counts of {trials} trials")
        k0, k1, k2 = (np.round(k) for k in counts)
        if np.any(k0 + k1 + k2 != n_acc):
            raise ValueError(f"RID {run.rid}: accepted counts do not sum to trials minus erasures")
        x = (np.asarray(run.axes[prefix + axis])[mask] if prefix + axis in run.axes
             else np.full(len(k0), run.params[prefix + axis]))
        columns.append(np.column_stack([np.asarray(x, dtype=float),
                                        k0, k1, k2, k_erased, np.full(len(k0), trials)]))
    data = np.concatenate(columns)
    if not len(data):
        raise ValueError("No observations selected for the Bell-state fit")
    x, index = np.unique(data[:, 0], return_inverse=True)
    pooled = [np.bincount(index, weights=k).astype(int) for k in data[:, 1:].T]
    return (x, *pooled)


def pool_repeats(*runs: NDScanRun) -> NDScanRun:
    """Copy of a 1D scan with repeats (and runs) merged and Clopper-Pearson errors recomputed."""
    run = runs[0]
    axis = run.axis_metadata[0]["param"]["fqn"]
    x, k0, k1, k2, ke, n = _pooled_counts(runs, axis[len(_prefix(run)):])
    acc = k0 + k1 + k2
    channels, errors = {}, {}
    for name, k, total in (("P_0", k0, acc), ("P_1", k1, acc), ("P_2", k2, acc), ("Erasure", ke, n)):
        values = np.array([binom_onesided(int(a), int(b)) for a, b in zip(k, total)])
        channels[name], errors[name] = values[:, 0], values[:, 1]
    # ARTIQ convention: parity = P0 + P2 - P1 = 1 - 2 P1, error 2 * err(P1).
    channels["Parity"] = 1 - 2 * channels["P_1"]
    errors["Parity"] = 2 * errors["P_1"]
    axes = {"axis_0": x, axis: x}
    return replace(run, axes=axes, channels=channels, channel_errors=errors,
                   raw_axes=dict(axes), raw_channels=dict(channels), raw_channel_errors=dict(errors))


def _check_runs(scan_runs: Sequence[NDScanRun], parity_runs: Sequence[NDScanRun]) -> float:
    """Validate error-detected gate runs; return the parity runs' pulse time in µs."""
    for run in (*scan_runs, *parity_runs):
        prefix = _prefix(run)
        if not (run.params[prefix + "logical_gate"] and run.params[prefix + "detect_erasures"]):
            raise ValueError(f"RID {run.rid} is not an error-detected logical gate")
    for run in parity_runs:
        if not run.params[_prefix(run) + "scan_analysis_phase"]:
            raise ValueError(f"RID {run.rid} does not scan the analysis phase")
    times = {float(run.params[_prefix(run) + "pulse_time"]) for run in parity_runs}
    if len(times) != 1:
        raise ValueError(f"Parity runs use different pulse times: {sorted(times)}")
    return times.pop() * 1e6


@dataclass
class LogicalGateFidelityResult:
    """Joint MLE of the error-detected Bell state and its parametric-bootstrap errors."""

    population_rid: int
    parity_rids: Tuple[int, ...]
    parity_pulse_time_us: float
    fidelity: float
    fidelity_err: float
    fidelity_err_minus: float
    fidelity_err_plus: float
    fidelity_lower_95: float
    p00: float
    p11: float
    p_pop: float
    p_pop_err: float
    amplitude: float
    amplitude_err: float
    params: Dict[str, float]
    param_errs: Dict[str, float]
    erasure_at_parity_time: float
    erasure_at_parity_time_err: float
    coherence_bound_active: bool
    nll: float
    pearson_chi2: Dict[str, float]
    dof: Dict[str, int]
    n_boot: int
    seed: Optional[int]
    parity_cov: Optional[np.ndarray] = None
    population_rids: Tuple[int, ...] = ()

    def parity_fit(self) -> ParityFitResult:
        """Fitted fringe in the radians convention of ``src.analysis.benchmarking.parity``."""
        return ParityFitResult(
            amplitude=self.params["A"], amplitude_err=self.param_errs["A"],
            frequency=1.0, frequency_err=0.0,
            phase_offset=-2 * np.pi * self.params["x0"],
            phase_offset_err=2 * np.pi * self.param_errs["x0"],
            baseline=self.params["C"], baseline_err=self.param_errs["C"],
            in_radians=True, cov=self.parity_cov)

DIRECT_PARAM_NAMES = ("P0", "P2", "A", "x0", "C")
# Box bounds of the unconstrained parametrisation (s, q, a, x0, C), see _direct_params.
_DIRECT_BOUNDS = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)]


@dataclass
class BellStateCounts:
    """Accepted (P0, P1, P2) counts at one pulse time plus parity counts pooled over runs."""

    k: np.ndarray
    k_erased: int
    n_trials: int
    phase_turns: np.ndarray
    k_even: np.ndarray
    n_accepted_parity: np.ndarray
    pulse_time_us: float


def extract_direct_counts(
    population_run: Union[NDScanRun, Sequence[NDScanRun]],
    parity_runs: Sequence[NDScanRun],
    *,
    population_masks: Optional[Sequence[np.ndarray]] = None,
    parity_masks: Optional[Sequence[np.ndarray]] = None,
) -> BellStateCounts:
    """Pool direct Bell populations and parity, optionally selecting a sweep point."""
    populations = [population_run] if isinstance(population_run, NDScanRun) else list(population_run)
    t_p = _check_runs(populations, parity_runs)
    t, k0, k1, k2, ke, n = _pooled_counts(populations, "pulse_time", population_masks)
    if len(t) != 1 or not np.isclose(t[0] * 1e6, t_p, rtol=0, atol=1e-6):
        raise ValueError(f"Population runs are not measured only at the parity pulse time {t_p} µs")
    phase, p0, p1, p2, _, _ = _pooled_counts(parity_runs, "analysis_phase", parity_masks)
    return BellStateCounts(
        k=np.array([k0[0], k1[0], k2[0]]), k_erased=int(ke[0]), n_trials=int(n[0]),
        phase_turns=phase, k_even=p0 + p2, n_accepted_parity=p0 + p1 + p2, pulse_time_us=t_p)


def _direct_params(u) -> np.ndarray:
    """(s, q, a, x0, C) -> (P0, P2, A, x0, C) with P1 >= 0, |C| + A <= 1 and A <= 2 sqrt(P0 P2)."""
    # Powell may probe a few ulps outside its box bounds at a boundary.
    # Keep those evaluations on the physical parameter domain as well.
    s, q, a = np.clip(u[:3], 0., 1.)
    x0, c = u[3:]
    p0, p2 = s * q, s * (1 - q)
    return np.array([p0, p2, a * min(2 * np.sqrt(p0 * p2), 1 - abs(c)), x0, c])


def _direct_parity(p, phase) -> np.ndarray:
    return p[4] + p[2] * np.cos(2 * np.pi * (phase - p[3]))


def _direct_nll(u, d: BellStateCounts) -> float:
    p = _direct_params(u)
    q = np.maximum([p[0], 1 - p[0] - p[1], p[1]], _EPS)
    pe = np.clip(0.5 * (1 + _direct_parity(p, d.phase_turns)), _EPS, 1 - _EPS)
    return -float(d.k @ np.log(q)
                  + np.sum(d.k_even * np.log(pe) + (d.n_accepted_parity - d.k_even) * np.log1p(-pe)))


def _direct_starts(d: BellStateCounts) -> list:
    n = d.k.sum()
    parity = 2 * d.k_even / d.n_accepted_parity - 1
    x = d.phase_turns
    design = np.column_stack([np.cos(2 * np.pi * x), np.sin(2 * np.pi * x), np.ones_like(x)])
    (a, b, _), *_ = np.linalg.lstsq(design, parity, rcond=None)
    s, q = 1 - d.k[1] / n, d.k[0] / max(d.k[0] + d.k[2], 1)
    return [[s, q, frac, np.arctan2(b, a) / (2 * np.pi), c] for frac in (0.95, 0.999) for c in (-0.005, 0.005)]


def _fit_direct(d: BellStateCounts, starts) -> Tuple[np.ndarray, float]:
    best = None
    for u0 in starts:
        res = minimize(_direct_nll, u0, args=(d,), method="L-BFGS-B", bounds=_DIRECT_BOUNDS)
        # The amplitude bound is a min() of two constraints; polish derivative-free.
        res = minimize(_direct_nll, res.x, args=(d,), method="Powell", bounds=_DIRECT_BOUNDS,
                       options={"xtol": 1e-10, "ftol": 1e-14, "maxiter": 20000})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


def _simulate_direct(p, d: BellStateCounts, rng) -> BellStateCounts:
    probs = np.clip([p[0], 1 - p[0] - p[1], p[1]], 0, None)
    pe = np.clip(0.5 * (1 + _direct_parity(p, d.phase_turns)), 0, 1)
    return replace(d, k=rng.multinomial(int(d.k.sum()), probs / probs.sum()),
                   k_even=rng.binomial(d.n_accepted_parity, pe))


@disk_cached()
def fit_direct_logical_gate_fidelity(
    population_run: Union[NDScanRun, Sequence[NDScanRun]],
    parity_runs: Sequence[NDScanRun],
    n_boot: int = 1000,
    seed: Optional[int] = 42,
    *,
    population_masks: Optional[Sequence[np.ndarray]] = None,
    parity_masks: Optional[Sequence[np.ndarray]] = None,
) -> LogicalGateFidelityResult:
    """Joint MLE of direct populations and parity; optional masks select a sweep point.

    Multiple population runs are pooled as integer counts, just as parity runs
    are. The likelihood, physical constraints and parametric bootstrap are
    identical for a single Bell benchmark and each selected noise-sweep point.
    """
    populations = [population_run] if isinstance(population_run, NDScanRun) else list(population_run)
    d = extract_direct_counts(populations, parity_runs,
                              population_masks=population_masks, parity_masks=parity_masks)
    return fit_bell_state_counts(d, n_boot, seed, population_rids=tuple(r.rid for r in populations),
                                 parity_rids=tuple(r.rid for r in parity_runs))


def fit_bell_state_counts(
    d: BellStateCounts,
    n_boot: int = 1000,
    seed: Optional[int] = 42,
    *,
    population_rids: Tuple[int, ...],
    parity_rids: Tuple[int, ...],
) -> LogicalGateFidelityResult:
    """Joint MLE and parametric bootstrap of already pooled Bell-state counts."""
    u_hat, nll = _fit_direct(d, _direct_starts(d))
    p_hat = _direct_params(u_hat)

    rng = np.random.default_rng(seed)
    boot = np.array([_direct_params(_fit_direct(db, [u_hat, _direct_starts(db)[0]])[0])
                     for db in (_simulate_direct(p_hat, d, rng) for _ in range(n_boot))])
    boot[:, 3] = p_hat[3] + (boot[:, 3] - p_hat[3] + 0.5) % 1 - 0.5  # fringe phase is 1-periodic
    f_boot = 0.5 * boot[:, :3].sum(axis=1)
    f_hat = 0.5 * float(p_hat[:3].sum())
    lo, hi = np.percentile(f_boot, [15.865, 84.135])
    fringe = np.column_stack([boot[:, 2], -2 * np.pi * boot[:, 3], boot[:, 4]])

    pe = np.clip(0.5 * (1 + _direct_parity(p_hat, d.phase_turns)), 1e-3, 1 - 1e-3)
    chi2 = float(np.sum((d.k_even - d.n_accepted_parity * pe) ** 2
                        / (d.n_accepted_parity * pe * (1 - pe))))
    erasure = d.k_erased / d.n_trials
    q0, q2, amp = map(float, p_hat[:3])
    return LogicalGateFidelityResult(
        population_rid=population_rids[0], population_rids=tuple(population_rids),
        parity_rids=tuple(parity_rids),
        parity_pulse_time_us=d.pulse_time_us,
        fidelity=f_hat, fidelity_err=float(np.std(f_boot)),
        fidelity_err_minus=float(max(0., f_hat - lo)), fidelity_err_plus=float(max(0., hi - f_hat)),
        fidelity_lower_95=float(np.percentile(f_boot, 5)),
        p00=q0, p11=q2, p_pop=q0 + q2, p_pop_err=float(np.std(boot[:, 0] + boot[:, 1])),
        amplitude=amp, amplitude_err=float(np.std(boot[:, 2])),
        params=dict(zip(DIRECT_PARAM_NAMES, map(float, p_hat))),
        param_errs=dict(zip(DIRECT_PARAM_NAMES, map(float, np.std(boot, axis=0)))),
        erasure_at_parity_time=erasure,
        erasure_at_parity_time_err=float(np.sqrt(erasure * (1 - erasure) / d.n_trials)),
        coherence_bound_active=bool(amp ** 2 > 4 * q0 * q2 - 1e-6),
        nll=nll, pearson_chi2=dict(parity=chi2), dof=dict(parity=len(d.phase_turns) - 3),
        n_boot=n_boot, seed=seed, parity_cov=np.cov(fringe, rowvar=False))
