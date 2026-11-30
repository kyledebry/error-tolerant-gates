"""Subspace leakage error randomized benchmarking (SLERB) of the logical entangling gate.

Protocol: Sutherland et al., arXiv:2510.09508. A sequence is l random Cliffords on the logical
pair {|00>, |11>} followed by the inversion Clifford, each compiled from the entangling gate at
four drive phases (13/6 entangling gates per Clifford on average). The readout always expects both
ions bright: both bright = survived, both dark = logical flip, one bright = leakage out of the
symmetric subspace.

Series "slerb" (quoted in the paper): lengths l = 0..5, 384 trials per scan point, every entangling
gate followed by the leakage check (deferred detection) and nothing else, so the number of checks and
the duration grow with the sequence. 113 blocks, RIDs 142296-145538 (17-18 Nov 2026), listed in
`data/inputs/slerb_selection.json` together with the gate-free comparison runs taken between its
blocks (`gate_free_comparison`). The per-point counts are reduced from the run files by
`src.analysis.benchmarking.slerb_blocks`.

Fit: multinomial maximum likelihood of the three outcome probabilities (SI Eq. S39 of the paper),
    P_surv = (1 - e)/3 + (1 - 2e)/2 * a^m + (1 - 4e)/6 * b^m,
    P_flip = (1 - e)/3 - (1 - 2e)/2 * a^m + (1 - 4e)/6 * b^m,
    P_leak = (1 + 2e)/3 - (1 - 4e)/3 * b^m,
    a = 1 - 2 eps_RB - eps_leak,  b = 1 - 3 eps_leak,  e = SPAM error,
and eps_2Q = (6/13) [(6/5) eps_RB + (4/5) eps_leak] (Eqs. 31, 32).

The paper sets m = l and treats the inversion Clifford as perfect, which holds at its l up to 200.
At l <= 5 the inversion is a sixth to a half of the sequence and its errors cannot be absorbed in
the SPAM term (the model's flip probability is exactly zero at m = 0). The quoted value therefore
counts the executed inversion as one more noisy Clifford, m = l + 1 for every l (an l = 0 sequence
is the inversion alone: a random logical Pauli, 2.00 entangling gates on average over the attempted trials
of the series, against 13/6 for a uniform Clifford). The inversion is thus counted: m = l + 1. `standard` holds
the m = l fit for comparison.
The gate-free comparison runs recorded n = 0, 8, 16 and 24 units; every recorded point is used.
Intervals are 68 % percentile intervals from a non-parametric bootstrap that resamples whole blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from config import RESULTS_DIR
from src.data.disk_cache import disk_cached
from src.analysis.benchmarking.slerb_blocks import SERIES_FILE, gate_free_cells, load_selection, series_points
from src.analysis.single_qubit.t_gate import wilson_score_interval

SLERB_SERIES = "slerb"  # the series quoted in the paper
GATES_PER_CLIFFORD = 13.0 / 6.0
N_BOOT = 2000


def n_cliffords(l, count_inverse: bool = True):
    """Number of noisy Cliffords in a length-l sequence (see module docstring)."""
    l = np.asarray(l, dtype=float)
    return l + 1.0 if count_inverse else l


def s39(m, eps_rb: float, eps_leak: float, eps_spam: float):
    """(P_surv, P_flip, P_leak) after m noisy Cliffords."""
    a = (1 - 2 * eps_rb - eps_leak) ** m
    b = (1 - 3 * eps_leak) ** m
    surv = (1 - eps_spam) / 3 + 0.5 * (1 - 2 * eps_spam) * a + (1 - 4 * eps_spam) * b / 6
    flip = (1 - eps_spam) / 3 - 0.5 * (1 - 2 * eps_spam) * a + (1 - 4 * eps_spam) * b / 6
    leak = (1 + 2 * eps_spam) / 3 - (1 - 4 * eps_spam) * b / 3
    return surv, flip, leak


def eps_2q(eps_rb: float, eps_leak: float) -> float:
    return (6.0 / 13.0) * (1.2 * eps_rb + 0.8 * eps_leak)


@dataclass(frozen=True)
class SLERBCell:
    l: int
    points: int
    attempted: int
    accepted: int
    survived: int
    flip: int
    leak: int
    gates_accepted: int
    gates_attempted: int

    @property
    def wrong(self) -> int:
        return self.flip + self.leak

    @property
    def mean_gates(self) -> float:
        """Mean number of entangling gates per attempted trial."""
        return self.gates_attempted / self.attempted

    @property
    def error_rate(self) -> float:
        return self.wrong / self.accepted

    @property
    def error_interval(self) -> Tuple[float, float]:
        return wilson_score_interval(self.wrong, self.accepted, z=1.0)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempted

    @property
    def acceptance_interval(self) -> Tuple[float, float]:
        return wilson_score_interval(self.accepted, self.attempted, z=1.0)


@dataclass(frozen=True)
class SLERBFit:
    eps_rb: float
    eps_leak: float
    eps_spam: float
    eps_2q: float
    eps_2q_interval: Tuple[float, float]
    eps_rb_interval: Tuple[float, float]
    eps_leak_interval: Tuple[float, float]
    eps_spam_interval: Tuple[float, float]


@dataclass(frozen=True)
class SLERBResult:
    series: str
    rids: Tuple[int, ...]
    cells: Tuple[SLERBCell, ...]
    fit: SLERBFit            # inversion counted (quoted)
    standard: SLERBFit       # m = l, inversion treated as perfect
    curve_gates: np.ndarray
    curve: np.ndarray
    curve_lower: np.ndarray
    curve_upper: np.ndarray
    acceptance_fit: Tuple[float, float]   # accepted fraction = c * rho ** gates
    acceptance_lower: np.ndarray
    acceptance_upper: np.ndarray

    @property
    def n_blocks(self) -> int:
        return len(self.rids)

    @property
    def accepted(self) -> int:
        return sum(c.accepted for c in self.cells)

    @property
    def wrong(self) -> int:
        return sum(c.wrong for c in self.cells)

    def acceptance_curve(self, gates: np.ndarray) -> np.ndarray:
        c, rho = self.acceptance_fit
        return c * rho ** np.asarray(gates, dtype=float)


def _cells(points: List[Dict]) -> Tuple[SLERBCell, ...]:
    out = []
    for l in sorted({p["l"] for p in points}):
        sel = [p for p in points if p["l"] == l]
        tot = lambda k: int(sum(p[k] for p in sel))  # noqa: E731
        out.append(SLERBCell(l=l, points=len(sel), attempted=tot("attempted"), accepted=tot("accepted"),
                             survived=tot("survived"), flip=tot("flip"), leak=tot("leak"),
                             gates_accepted=tot("gates_accepted"), gates_attempted=tot("gates_attempted")))
    return tuple(out)


def _fit_counts(counts: np.ndarray, m: np.ndarray) -> np.ndarray:
    """counts: rows of (survived, flip, leak) per length; m: noisy Cliffords per length."""
    def nll(x):
        ps, pf, pk = s39(m, *x)
        return -float(np.sum(counts[:, 0] * np.log(np.maximum(ps, 1e-12))
                             + counts[:, 1] * np.log(np.maximum(pf, 1e-12))
                             + counts[:, 2] * np.log(np.maximum(pk, 1e-12))))
    res = minimize(nll, [3e-4, 1e-4, 5e-4], method="L-BFGS-B", bounds=[(0, 0.05)] * 3)
    return res.x


def _acceptance_fit(gates: np.ndarray, accepted: np.ndarray, attempted: np.ndarray) -> Tuple[float, float]:
    def nll(x):
        p = np.clip(x[0] * x[1] ** gates, 1e-9, 1 - 1e-9)
        return -float(np.sum(accepted * np.log(p) + (attempted - accepted) * np.log1p(-p)))
    res = minimize(nll, [0.7, 0.94], method="L-BFGS-B", bounds=[(0.05, 1.0), (0.5, 1.0)])
    return float(res.x[0]), float(res.x[1])


def _interval(samples: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(samples, [15.865, 84.135])
    return float(lo), float(hi)


@disk_cached(SERIES_FILE)
def _analyze(series: str, n_boot: int) -> SLERBResult:
    points = series_points(series)
    cells = _cells(points)
    ls = np.array([c.l for c in cells], dtype=float)
    by_l = {c.l: [p for p in points if p["l"] == c.l] for c in cells}
    curve_m = np.linspace(0.0, 6.5, 200)
    curve_gates = GATES_PER_CLIFFORD * curve_m

    def table(sample: Dict[int, List[Dict]]) -> np.ndarray:
        return np.array([[sum(p[k] for p in sample[int(l)]) for k in ("survived", "flip", "leak")] for l in ls], float)

    def acceptance(sample: Dict[int, List[Dict]]) -> Tuple[float, float]:
        att = np.array([sum(p["attempted"] for p in sample[int(l)]) for l in ls], float)
        acc = np.array([sum(p["accepted"] for p in sample[int(l)]) for l in ls], float)
        gat = np.array([sum(p["gates_attempted"] for p in sample[int(l)]) for l in ls], float) / att
        return _acceptance_fit(gat, acc, att)

    best = {inv: _fit_counts(table(by_l), n_cliffords(ls, inv)) for inv in (True, False)}
    best_acc = acceptance(by_l)
    rng = np.random.default_rng(20261111)
    boot = {True: [], False: []}
    curves, acc_curves = [], []
    by_block = {}
    for p in points:
        by_block.setdefault(p["rid"], []).append(p)
    block_rids = sorted(by_block)
    for _ in range(n_boot):  # resample whole blocks
        drawn = [q for i in rng.integers(0, len(block_rids), len(block_rids)) for q in by_block[block_rids[i]]]
        sample = {l: [q for q in drawn if q["l"] == l] for l in by_l}
        counts = table(sample)
        for inv in (True, False):
            boot[inv].append(_fit_counts(counts, n_cliffords(ls, inv)))
        _, pf, pk = s39(curve_m, *boot[True][-1])
        curves.append(pf + pk)
        c, rho = acceptance(sample)
        acc_curves.append(c * rho ** curve_gates)

    def make(inv: bool) -> SLERBFit:
        b = np.array(boot[inv])
        e2 = (6.0 / 13.0) * (1.2 * b[:, 0] + 0.8 * b[:, 1])
        x = best[inv]
        interval = _interval(e2)
        return SLERBFit(eps_rb=float(x[0]), eps_leak=float(x[1]), eps_spam=float(x[2]), eps_2q=eps_2q(x[0], x[1]),
                        eps_2q_interval=interval, eps_rb_interval=_interval(b[:, 0]),
                        eps_leak_interval=_interval(b[:, 1]), eps_spam_interval=_interval(b[:, 2]))

    _, pf, pk = s39(curve_m, *best[True])
    lo, hi = np.percentile(np.array(curves), [15.865, 84.135], axis=0)
    a_lo, a_hi = np.percentile(np.array(acc_curves), [15.865, 84.135], axis=0)
    rids = tuple(load_selection()["series"][series]["blocks"])
    return SLERBResult(series=series, rids=rids, cells=cells, fit=make(True),
                       standard=make(False), curve_gates=curve_gates, curve=pf + pk, curve_lower=lo,
                       curve_upper=hi, acceptance_fit=best_acc, acceptance_lower=a_lo, acceptance_upper=a_hi)


def gate_free_comparison(series: str = SLERB_SERIES) -> Dict:
    """Gate-free comparison taken inside the quoted run: n units of one RF pulse and one leakage check, no
    entangling gate. Binomial ML of the wrong fraction among accepted trials, q0 + r n; r is the undetected error
    of one gate-free unit, to be set against the SLERB error per gate (whose unit is one gate and its check)."""
    cells = gate_free_cells(series)
    n = np.array([c["n"] for c in cells], float)
    w = np.array([c["wrong"] for c in cells], float)
    a = np.array([c["accepted"] for c in cells], float)
    t = np.array([c["attempted"] for c in cells], float)

    def nll(x):
        q = np.clip(x[0] + x[1] * n, 1e-9, 0.5)
        return -float(np.sum(w * np.log(q) + (a - w) * np.log1p(-q)))
    res = minimize(nll, [1e-3, 5e-5], method="Nelder-Mead", options=dict(xatol=1e-11, fatol=1e-13, maxiter=5000))
    q = res.x[0] + res.x[1] * n
    wt = a / (q * (1 - q))
    cov = np.linalg.inv(np.array([[wt.sum(), (wt * n).sum()], [(wt * n).sum(), (wt * n * n).sum()]]))
    rejected = float(-np.polyfit(n, np.log(a / t), 1)[0])
    return dict(cells=cells, wrong_per_unit=float(res.x[1]), wrong_per_unit_err=float(np.sqrt(cov[1, 1])),
                intercept=float(res.x[0]), rejected_per_unit=rejected,
                unit="one RF pulse and one leakage check, no entangling gate")


def analyze_slerb(series: str = SLERB_SERIES, n_boot: int = N_BOOT) -> SLERBResult:
    """SLERB result of a series of `data/inputs/slerb_selection.json` (default: the quoted one)."""
    return _analyze(series, n_boot)


def summary_text(r: SLERBResult) -> str:
    f, s = r.fit, r.standard
    lines = [
        f"SLERB series {r.series}: {r.n_blocks} blocks, RIDs {r.rids[0]}-{r.rids[-1]}, "
        f"{r.wrong} wrong outcomes in {r.accepted} accepted trials",
        "  l  points attempted accepted  flip  leak  mean gates  accepted fraction",
    ]
    for c in r.cells:
        lines.append(f"  {c.l}  {c.points:6d} {c.attempted:9d} {c.accepted:8d} {c.flip:5d} {c.leak:5d}"
                     f"  {c.mean_gates:10.2f}  {c.acceptance_rate:.3f}")
    for label, x in (("inversion counted (quoted)", f), ("standard, m = l", s)):
        lines += [
            f"  {label}: eps_2Q = {x.eps_2q * 1e4:.2f}e-4  68 % [{x.eps_2q_interval[0] * 1e4:.2f}, {x.eps_2q_interval[1] * 1e4:.2f}]e-4",
            f"      eps_RB {x.eps_rb * 1e4:.2f}e-4 [{x.eps_rb_interval[0] * 1e4:.2f}, {x.eps_rb_interval[1] * 1e4:.2f}],"
            f" eps_leak {x.eps_leak * 1e4:.2f}e-4 [{x.eps_leak_interval[0] * 1e4:.2f}, {x.eps_leak_interval[1] * 1e4:.2f}],"
            f" SPAM {x.eps_spam * 1e4:.2f}e-4 [{x.eps_spam_interval[0] * 1e4:.2f}, {x.eps_spam_interval[1] * 1e4:.2f}]",
        ]
    c, rho = r.acceptance_fit
    lines.append(f"  accepted fraction = {c:.3f} * {rho:.4f}^gates")
    return "\n".join(lines) + "\n"


def save_slerb_results(result: SLERBResult, output_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    out = Path(output_dir) if output_dir else RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    f, s = result.fit, result.standard
    payload = dict(
        series=result.series, rids=list(result.rids), blocks=result.n_blocks, accepted=result.accepted,
        wrong=result.wrong,
        cells=[dict(l=c.l, points=c.points, attempted=c.attempted, accepted=c.accepted, flip=c.flip, leak=c.leak,
                    mean_gates=c.mean_gates) for c in result.cells],
        quoted=dict(eps_2q=f.eps_2q, interval=list(f.eps_2q_interval), eps_rb=f.eps_rb, eps_leak=f.eps_leak,
                    eps_spam=f.eps_spam, convention="inversion Clifford counted"),
        standard=dict(eps_2q=s.eps_2q, interval=list(s.eps_2q_interval), eps_rb=s.eps_rb, eps_leak=s.eps_leak,
                      eps_spam=s.eps_spam, convention="m = l"),
    )
    payload["gate_free_comparison"] = gate_free_comparison(result.series)
    json_path, txt_path = out / "slerb_benchmarking_results.json", out / "slerb_benchmarking_results.txt"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    txt_path.write_text(summary_text(result), encoding="utf-8")
    return json_path, txt_path
