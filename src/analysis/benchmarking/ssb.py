"""Symmetric stabilizer benchmarking (SSB) of the logical entangling gate.

``GateHistoricalFixedSSB`` (the name of the experiment class in the control software) runs hold the number of random logical Cliffords and erasure checks
fixed and vary only the number of entangling gates inserted between them (m = 0, 8 or 16 added
gates, plus two fixed boundary gates, so g = m + 2 in total). The growth of the wrong-outcome
probability with m therefore isolates the error of the entangling gate.

Data (``SSB_POOLS``):

* ``"ssb"``: the SSB data set (20-26 Nov 2026): 16 fixed slots with 32 deferred checks,
  m = 0, 8, 16 inserted gates (2, 10, 18 in total), both readout targets. 69 blocks, RIDs
  147781-155626, listed in ``data/inputs/ssb_selection.json``; the per-block counts over the
  counted scan points are reduced from the run files by ``src.analysis.benchmarking.ssb_blocks``. This is the SSB
  result of the paper (Fig. 1b, Methods Fig. f and the SSB budget), quoted with the two-offset
  estimator ``fit_two_offset``.

Per-trial outcome codes (``Trial_outcomes``): 0 accepted and correct, 1 accepted and wrong,
2 erased by a mid-sequence check, 3 erased by the final check.

Model and uncertainty (accepted trials, pooled over runs, per readout target t):

    w_m ~ Binomial(a_m, q_m),   q_m = 1 - a_t F^m,

with 1 - F the error per entangling gate and 1 - a_t the wrong probability of target t with no added
gates (preparation, readout, Cliffords, checks and the two boundary gates). The quoted value is the
binomial maximum-likelihood 1 - F (``fit_two_offset``); the uncertainty is its observed-information
error, with the lower end clipped at zero gate error. These are counting uncertainties: the model
does not include run-to-run scatter.

The per-gate error budget is in ``src/analysis/error_budget/ssb_budget.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm

from config import RESULTS_DIR
from src.analysis.benchmarking import ssb_blocks
from src.data.disk_cache import disk_cached
from src.analysis.single_qubit.t_gate import wilson_score_interval

SSB_POOLS: Dict[str, str] = {  # pool name -> file listing its blocks
    "ssb": ssb_blocks.SELECTION_FILE,
}
_POOL_BLOCKS = {"ssb": ssb_blocks.pool_blocks}
DEFAULT_POOL = "ssb"
FIG2_POOL = "ssb"  # the SSB result shown in the figures


@lru_cache(maxsize=None)
def _pool_blocks(pool: str) -> Tuple[Dict, ...]:
    return tuple(_POOL_BLOCKS[pool]())


def load_pool_blocks(pool: str = DEFAULT_POOL) -> List[Dict]:
    """Per-block counts of an SSB pool (one entry per block, run order), reduced from the run files."""
    return list(_pool_blocks(pool))


def pool_rids(pool: str = DEFAULT_POOL) -> Tuple[int, ...]:
    """Block RIDs of an SSB pool."""
    return tuple(block["rid"] for block in load_pool_blocks(pool=pool))


BOUNDARY_GATES = 2


@dataclass(frozen=True)
class SSBCell:
    """Pooled outcome counts for one number of added gates."""

    n_added: int
    attempted: int
    accepted: int
    wrong: int
    mid_erased: int
    final_erased: int

    @property
    def n_gates(self) -> int:
        return self.n_added + BOUNDARY_GATES

    @property
    def error_rate(self) -> float:
        return self.wrong / self.accepted

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempted

    @property
    def error_interval(self) -> Tuple[float, float]:
        return wilson_score_interval(self.wrong, self.accepted, z=1.0)

    @property
    def acceptance_interval(self) -> Tuple[float, float]:
        return wilson_score_interval(self.accepted, self.attempted, z=1.0)


@dataclass(frozen=True)
class SSBResult:
    """Pooled counts, error per gate and fitted curves."""

    cells: Tuple[SSBCell, ...]
    rids: Tuple[int, ...]
    error_per_gate: float  # binomial maximum-likelihood r (unconstrained)
    error_minus: float  # 1-sigma observed-information error, lower end clipped at r = 0
    error_plus: float  # 1-sigma observed-information error
    upper_95: float  # one-sided 95% upper limit, r + 1.645 sigma
    baseline_wrong: float  # accepted-weighted mean over readout targets of the offsets 1 - a_t
    curve_gates: np.ndarray
    curve_lower: np.ndarray  # pointwise 16-84% band of Gaussian draws of the fit parameters
    curve_upper: np.ndarray
    acceptance_a0: float  # accepted fraction A(n) = A0 * gamma^n
    acceptance_gamma: float
    acceptance_cov: np.ndarray

    @property
    def interval_68(self) -> Tuple[float, float]:
        """r - error_minus to r + error_plus (1 sigma, lower end clipped at zero)."""
        return self.error_per_gate - self.error_minus, self.error_per_gate + self.error_plus

    def error_curve(self, n_gates: np.ndarray) -> np.ndarray:
        """Maximum-likelihood wrong probability versus total gates."""
        n = np.asarray(n_gates, float) - BOUNDARY_GATES
        return -np.expm1(np.log1p(-self.baseline_wrong) + n * np.log1p(-self.error_per_gate))

    def acceptance_curve(self, n_gates: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Accepted fraction and its 1-sigma band versus total gates."""
        n = np.asarray(n_gates, float) - BOUNDARY_GATES
        a0, g = self.acceptance_a0, self.acceptance_gamma
        fit = a0 * g ** n
        jac = np.vstack([g ** n, a0 * n * g ** (n - 1.0)])
        sigma = np.sqrt(np.maximum(np.sum((jac.T @ self.acceptance_cov) * jac.T, axis=1), 0.0))
        return fit, np.clip(fit - sigma, 0, 1), np.clip(fit + sigma, 0, 1)


def pooled_cells(rids: Iterable[int], pool: str = DEFAULT_POOL) -> Tuple[SSBCell, ...]:
    """Pool the outcome counts of the pool blocks ``rids`` by added-gate count."""
    wanted = set(rids)
    blocks = [block for block in load_pool_blocks(pool=pool) if block["rid"] in wanted]
    if len(blocks) != len(wanted):
        missing = sorted(wanted - {block["rid"] for block in blocks})
        raise KeyError(f"RIDs not in the {pool} SSB pool: {missing[:5]}")
    cells: List[SSBCell] = []
    keys = {key for block in blocks for key in block if key[:1] == "n" and key[1:].isdigit()}
    for n in sorted(int(key[1:]) for key in keys):
        total = {k: sum(block[f"n{n}"][k] for block in blocks)
                 for k in ("attempted", "accepted", "wrong", "mid_erased", "final_erased")}
        cells.append(SSBCell(n_added=n, **total))
    return tuple(cells)


def _fit_acceptance(cells: Tuple[SSBCell, ...]) -> Tuple[float, float, np.ndarray]:
    """Fit A(n) = A0 * gamma^n to the pooled accepted fractions."""
    n = np.array([c.n_added for c in cells], float)
    y = np.array([c.acceptance_rate for c in cells])
    err = np.array([np.sqrt(c.acceptance_rate * (1 - c.acceptance_rate) / c.attempted) for c in cells])
    popt, pcov = curve_fit(lambda x, a0, g: a0 * g ** x, n, y, p0=[y[0], 0.9], sigma=err, absolute_sigma=True)
    dof = len(n) - 2
    if dof > 0:
        chi2_red = float(np.sum(((y - popt[0] * popt[1] ** n) / err) ** 2)) / dof
        pcov = pcov * max(1.0, chi2_red)
    return float(popt[0]), float(popt[1]), pcov


@disk_cached(*SSB_POOLS.values())
def _analyze(pool: str = DEFAULT_POOL) -> SSBResult:
    rids = tuple(pool_rids(pool))
    cells = pooled_cells(rids, pool)
    gates = np.linspace(0.0, max(c.n_gates for c in cells) + 2.0, 401)  # past the x limit of the figures
    a0, gamma, cov = _fit_acceptance(cells)
    return _two_offset_result(cells, rids, pool, gates, a0, gamma, cov)


def _two_offset_result(cells, rids, pool, gates, a0, gamma, cov) -> SSBResult:
    """SSBResult quoted with the two-offset estimator: value and symmetric observed-information error
    (lower end clipped at r = 0). Curve: the accepted-weighted mean over readout targets of 1 - a_t F^m; band:
    16-84 % of draws from the fit's Gaussian with r >= 0 (draws with r < 0 set to 0)."""
    blocks = load_pool_blocks(pool=pool)
    fit = fit_two_offset(_target_cells(blocks))
    share = {t: sum(a for (u, _), (a, _) in _target_cells(blocks).items() if u == t) for t in fit["targets"]}
    total = sum(share.values())
    weights = np.array([share[t] / total for t in fit["targets"]])
    m = np.clip(gates - BOUNDARY_GATES, 0.0, None)
    draws = np.random.default_rng(20261120).multivariate_normal(fit["theta"], fit["cov"], size=40000)
    draws[:, -1] = np.minimum(draws[:, -1], 0.0)
    curves = sum(w * -np.expm1(draws[:, [i]] + m[None, :] * draws[:, [-1]]) for i, w in enumerate(weights))
    lower, upper = np.quantile(curves, [norm.cdf(-1), norm.cdf(1)], axis=0)
    value, sigma = fit["value"], fit["sigma"]
    baseline = float(weights @ np.array([fit["offsets"][t] for t in fit["targets"]]))
    return SSBResult(cells=cells, rids=tuple(rids), error_per_gate=value, error_minus=min(sigma, value),
                     error_plus=sigma, upper_95=value + 1.6449 * sigma, baseline_wrong=baseline,
                     curve_gates=gates, curve_lower=lower, curve_upper=upper,
                     acceptance_a0=a0, acceptance_gamma=gamma, acceptance_cov=cov)


@lru_cache(maxsize=4)
def analyze_ssb(pool: str = DEFAULT_POOL) -> SSBResult:
    """SSB error per gate of all blocks of ``pool``, quoted with the two-offset estimator."""
    return _analyze(pool)


def save_ssb_results(result: SSBResult, output_dir: Optional[Path] = None,
                     label: str = "full pool") -> Tuple[Path, Path]:
    """Write the pooled counts and error per gate to results."""
    folder = Path(output_dir) if output_dir is not None else RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    lo, hi = result.interval_68
    data = dict(
        pool=label, rids=list(result.rids), model=("q_m = 1 - a_t (1 - r)^m with one offset a_t per readout target t; unconstrained binomial maximum "
               "likelihood, observed-information 1-sigma error (lower end clipped at r = 0), upper limit r + 1.645 sigma"),
        error_per_gate=result.error_per_gate, interval_68=[lo, hi], error_minus=result.error_minus,
        error_plus=result.error_plus, upper_95=result.upper_95,
        fidelity_per_gate=1 - result.error_per_gate, baseline_wrong=result.baseline_wrong,
        cells=[dict(n_added=c.n_added, n_gates=c.n_gates, attempted=c.attempted, accepted=c.accepted,
                    wrong=c.wrong, mid_erased=c.mid_erased, final_erased=c.final_erased)
               for c in result.cells])
    json_path, txt_path = folder / "ssb_benchmarking_results.json", folder / "ssb_benchmarking_results.txt"
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    lines = [f"SSB error per entangling gate ({len(result.rids)} blocks, {label})",
             f"r = ({result.error_per_gate * 1e4:.2f} +{result.error_plus * 1e4:.2f} "
             f"-{result.error_minus * 1e4:.2f}) x 10^-4; 1-sigma interval [{lo * 1e4:.2f}, {hi * 1e4:.2f}] x 10^-4",
             f"95% upper limit (r + 1.645 sigma): {result.upper_95 * 1e4:.2f} x 10^-4",
             "Added  Total  Wrong/accepted  Accepted/attempted"]
    lines += [f"{c.n_added:5d}  {c.n_gates:5d}  {c.wrong}/{c.accepted}  {c.accepted}/{c.attempted}"
              for c in result.cells]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, txt_path


def fit_two_offset(cells: Dict[Tuple[str, int], Tuple[int, int]]) -> Dict[str, float]:
    """Two-offset estimator (used for the SSB data set) on pooled counts {(target, m): (accepted, wrong)}: binomial maximum likelihood
    of q = 1 - a_t F^m with one F and one offset a_t per readout target; returns 1 - F, its observed-information
    error, the per-target offsets 1 - a_t and the covariance of (log a_bright, log a_dark, log F)."""
    keys = sorted(k for k, v in cells.items() if v[0] > 0)
    targets = sorted({t for t, _ in keys})
    acc = np.array([cells[k][0] for k in keys], float)
    wrong = np.array([cells[k][1] for k in keys], float)
    design = np.array([[1.0 if t == u else 0.0 for u in targets] + [float(m)] for t, m in keys]).T
    if wrong.sum() <= 0 or len({m for _, m in keys}) < 2:
        raise ValueError("counts do not determine an error per gate")

    def derivatives(theta):
        x = theta @ design
        p, q = np.exp(x), -np.expm1(x)
        return design @ ((acc - wrong) - wrong * p / q), -(design * (wrong * p / q ** 2)) @ design.T

    theta = np.array([np.log1p(-wrong.sum() / acc.sum())] * len(targets) + [0.0])
    for _ in range(200):
        grad, hess = derivatives(theta)
        step = -np.linalg.solve(hess, grad)
        t = 1.0
        while np.any((theta + t * step) @ design >= 0) and t > 1e-12:
            t /= 2
        theta = theta + t * step
        if np.abs(t * step).max() < 1e-14:
            break
    _, hess = derivatives(theta)
    cov = np.linalg.inv(-hess)
    return dict(value=float(-np.expm1(theta[-1])), sigma=float(np.exp(theta[-1]) * np.sqrt(cov[-1, -1])),
                offsets={t: float(-np.expm1(theta[i])) for i, t in enumerate(targets)}, theta=theta.tolist(),
                cov=cov.tolist(), targets=targets)


def _target_cells(blocks: Iterable[Dict]) -> Dict[Tuple[str, int], Tuple[int, int]]:
    totals: Dict[Tuple[str, int], List[int]] = {}
    for block in blocks:
        for key, cell in block.items():
            if key[:1] == "n" and key[1:].isdigit():
                for t, c in cell["targets"].items():
                    x = totals.setdefault((t, int(key[1:])), [0, 0])
                    x[0] += c["accepted"]; x[1] += c["wrong"]
    return {k: (v[0], v[1]) for k, v in totals.items()}


def quoted_fit(pool: str) -> Dict[str, float]:
    """The pool's quoted estimate: the two-offset fit."""
    blocks = load_pool_blocks(pool=pool)
    return fit_two_offset(_target_cells(blocks))


def cumulative_error(pool: str = DEFAULT_POOL, min_blocks: int = 10) -> List[Dict[str, float]]:
    """Error per gate of the first k blocks of ``pool`` (run order), for k = min_blocks .. all: attempted
    trials so far (every gate count), blocks, error and its observed-information error."""
    blocks = load_pool_blocks(pool=pool)
    keys = sorted({k for b in blocks for k in b if k[:1] == "n" and k[1:].isdigit()}, key=lambda k: int(k[1:]))
    attempted, rows = 0, []
    for i, block in enumerate(blocks, start=1):
        for k in keys:
            attempted += block[k]["attempted"]
        if i < min_blocks:
            continue
        try:
            fit = fit_two_offset(_target_cells(blocks[:i]))
            error, sigma = fit["value"], fit["sigma"]
        except (ValueError, np.linalg.LinAlgError):
            continue
        rows.append(dict(blocks=i, rid=block["rid"], attempted=attempted, error=error, sigma=sigma))
    return rows
