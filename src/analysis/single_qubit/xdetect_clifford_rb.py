"""Logical Clifford RB with error-detecting (not correctable) Cliffords: raw and post-selected fidelity.

ARTIQ ``RBQECXDetect`` (NDScan/rb_qec_xdetect.py, variant ``analytic``): one ion in the J_x
error-detecting code, m random Cliffords + inverse, a mid-sequence erasure detection every
``detect_every`` Cliffords (a bright detection ends the trial as erased), then the three-step
readout (erasure, correct -5/2, wrong +5/2). Channels per point: Erasure = erased / trials,
Dark = wrong code state / trials, so the counts are exact.

  raw           F(m) = correct / trials
  post-selected F(m) = correct / (trials - erased)
Points pool all runs at each m; error bars are 1-sigma Wilson score intervals.

Fit: leakage-aware RB with code-space asymptote 0 (erased trials end and never return), i.e.
code population T(m) = t0 lam^m and post-selected P(m) = (1 + b p^m) / 2, by maximum likelihood
on the multinomial (erased, correct, dark) counts at each m. Per Clifford: erasure 1 - lam,
post-selected fidelity (1 + p)/2, raw fidelity lam (1 + p)/2. Uncertainties: percentiles of a
parametric bootstrap (counting statistics only); goodness of fit: deviance G^2.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from config import RESULTS_DIR
from src.analysis.single_qubit.t_gate import wilson_score_interval
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

FIGURE_ID = "main.fig_logical_clifford_rb"
RESULT_NAME = "xdetect_clifford_rb_results"
RIDS = (114147, 114149, 114150)
PREFIX = "rb_qec_xdetect.RBQECXDetect."
PARAM_NAMES = ("t0", "lam", "b", "p")
N_BOOT = 1000
SEED = 114147
BAND = (15.87, 84.13)
_EPS = 1e-300


def pooled_counts(runs: Sequence[NDScanRun]) -> Dict[str, np.ndarray]:
    """Trials, erased and dark counts summed over all runs at each sequence length."""
    pooled: Dict[int, np.ndarray] = {}
    for run in runs:
        trials = int(run.params[PREFIX + "trials"])
        lengths = np.asarray(run.axes[PREFIX + "sequence_length"]).astype(int)
        counts = np.column_stack([np.full(len(lengths), trials)]
                                 + [np.asarray(run.channels[c], dtype=float) * trials for c in ("Erasure", "Dark")])
        if np.max(np.abs(counts - np.round(counts))) > 1e-6:
            raise ValueError(f"RID {run.rid}: Erasure/Dark are not counts of {trials} trials")
        for m, row in zip(lengths, np.round(counts).astype(int)):
            pooled[m] = pooled.get(m, 0) + row
    m = np.array(sorted(pooled))
    n, erased, dark = np.array([pooled[k] for k in m]).T
    return {"m": m, "trials": n, "erased": erased, "dark": dark}


def outcome_probabilities(m: np.ndarray, params: np.ndarray) -> np.ndarray:
    """(erased, correct, dark) probabilities after m Cliffords, shape (len(m), 3)."""
    t0, lam, b, p = params
    m = np.asarray(m, dtype=float)
    code = t0 * lam**m
    post = 0.5 * (1 + b * p**m)
    return np.column_stack([1 - code, code * post, code * (1 - post)])


def per_clifford(params: np.ndarray) -> Dict[str, float]:
    _, lam, _, p = params
    raw, post = lam * (1 + p) / 2, (1 + p) / 2
    return {"raw_error": 1 - raw, "post_selected_error": 1 - post, "erasure": 1 - lam,
            "raw_fidelity": raw, "post_selected_fidelity": post}


def _nll(params: np.ndarray, m: np.ndarray, counts: np.ndarray) -> float:
    return -float(np.sum(counts * np.log(np.maximum(outcome_probabilities(m, params), _EPS))))


def _fit(m: np.ndarray, counts: np.ndarray, start: np.ndarray) -> np.ndarray:
    res = minimize(_nll, start, args=(m, counts), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 4)
    # Polish derivative-free: the optimum sits close to the p = 1 and b = 1 bounds.
    res = minimize(_nll, res.x, args=(m, counts), method="Powell", bounds=[(0.0, 1.0)] * 4,
                   options={"xtol": 1e-12, "ftol": 1e-14})
    return res.x


def _start(m: np.ndarray, counts: np.ndarray) -> np.ndarray:
    accepted = 1 - counts[:, 0] / counts.sum(axis=1)
    slope, intercept = np.polyfit(m, np.log(np.maximum(accepted, 1e-3)), 1)
    return np.array([min(np.exp(intercept), 1.0), min(np.exp(slope), 1.0), 0.99, 0.9999])


@dataclass
class XDetectRBFit:
    """Multinomial MLE of the error-detecting RB decay with parametric-bootstrap uncertainties."""

    lengths: np.ndarray
    counts: np.ndarray  # (erased, correct, dark) per length
    params: np.ndarray
    boot: np.ndarray  # bootstrap parameter samples, (n_boot, 4)
    deviance: float
    dof: int

    @property
    def trials(self) -> np.ndarray:
        return self.counts.sum(axis=1)

    @property
    def accepted(self) -> np.ndarray:
        return self.counts[:, 1] + self.counts[:, 2]

    def measured(self) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Raw and post-selected fidelity with Wilson score (lower, upper) bounds per length."""
        out = {}
        for key, n in (("raw", self.trials), ("post_selected", self.accepted)):
            k = self.counts[:, 1]
            lo, hi = np.array([wilson_score_interval(int(a), int(b)) for a, b in zip(k, n)]).T
            out[key] = (k / n, lo, hi)
        return out

    def curves(self, m: np.ndarray, params: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        pr = outcome_probabilities(m, self.params if params is None else params)
        return {"raw": pr[:, 1], "post_selected": pr[:, 1] / (pr[:, 1] + pr[:, 2])}

    def bands(self, m: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        samples = [self.curves(m, b) for b in self.boot]
        return {k: tuple(np.percentile([s[k] for s in samples], BAND, axis=0)) for k in ("raw", "post_selected")}

    def per_clifford(self) -> Dict[str, Tuple[float, float, float]]:
        """Value and (lower, upper) bootstrap percentiles of the per-Clifford quantities."""
        best = per_clifford(self.params)
        samples = [per_clifford(b) for b in self.boot]
        return {k: (v, *np.percentile([s[k] for s in samples], BAND)) for k, v in best.items()}


def fit_xdetect_rb_counts(m: np.ndarray, counts: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> XDetectRBFit:
    m, counts = np.asarray(m, dtype=float), np.asarray(counts, dtype=int)
    params = _fit(m, counts, _start(m, counts))
    probs = outcome_probabilities(m, params)
    rng = np.random.default_rng(seed)
    n = counts.sum(axis=1)
    boot = np.array([_fit(m, np.array([rng.multinomial(k, q / q.sum()) for k, q in zip(n, probs)]), params)
                     for _ in range(n_boot)])
    nz = counts > 0
    deviance = 2 * float(np.sum(counts[nz] * np.log(counts[nz] / (n[:, None] * probs)[nz])))
    return XDetectRBFit(m, counts, params, boot, deviance, 2 * len(m) - len(PARAM_NAMES))


def analyze_xdetect_rb(rids: Sequence[int] = RIDS, figure_id: Optional[str] = FIGURE_ID,
                       n_boot: int = N_BOOT) -> XDetectRBFit:
    runs = [load_experiment(rid, figure_id=figure_id) for rid in rids]
    for run in runs:
        if run.params[PREFIX + "sigma"] != 0.0:
            raise ValueError(f"RID {run.rid} injects errors (sigma = {run.params[PREFIX + 'sigma']})")
    c = pooled_counts(runs)
    counts = np.column_stack([c["erased"], c["trials"] - c["erased"] - c["dark"], c["dark"]])
    return fit_xdetect_rb_counts(c["m"], counts, n_boot=n_boot)


def format_xdetect_rb(fit: XDetectRBFit, rids: Sequence[int] = RIDS) -> str:
    lines = [
        "Logical Clifford RB, error-detecting Cliffords (RBQECXDetect)",
        f"RIDs: {list(rids)}",
        f"Multinomial MLE (t_inf = 0); deviance G^2 = {fit.deviance:.2f} for {fit.dof} dof; "
        f"{len(fit.boot)} parametric-bootstrap samples, percentiles {BAND}",
        "Parameters: " + ", ".join(f"{k} = {v:.6f}" for k, v in zip(PARAM_NAMES, fit.params)),
    ]
    for k, (v, lo, hi) in fit.per_clifford().items():
        lines.append(f"  {k + ' per Clifford:':<38} {v:.6f} (-{v - lo:.6f}, +{hi - v:.6f})")
    v, lo, hi = fit.per_clifford()["post_selected_error"]
    lines.append(f"Post-selected error per Clifford: {v:.3g} (+{hi - v:.2g} / -{v - lo:.2g})")
    lines += ["", f"{'m':>5} {'trials':>6} {'erased':>6} {'dark':>5} {'F_raw [Wilson]':>26} {'F_post [Wilson]':>26}"]
    meas = fit.measured()
    for i, m in enumerate(fit.lengths):
        cells = [f"{meas[k][0][i]:.4f} [{meas[k][1][i]:.4f}, {meas[k][2][i]:.4f}]" for k in ("raw", "post_selected")]
        lines.append(f"{m:5.0f} {fit.trials[i]:6d} {fit.counts[i, 0]:6d} {fit.counts[i, 2]:5d} "
                     + " ".join(c.rjust(26) for c in cells))
    return "\n".join(lines) + "\n"


def save_xdetect_rb_results(fit: XDetectRBFit, rids: Sequence[int] = RIDS,
                            output_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    directory = Path(output_dir or RESULTS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    meas = fit.measured()
    data = {
        "rids": list(rids),
        "lengths": fit.lengths.tolist(),
        "trials": fit.trials.tolist(),
        "erased": fit.counts[:, 0].tolist(),
        "dark": fit.counts[:, 2].tolist(),
        **{f"{k}_fidelity": {"value": v[0].tolist(), "wilson_lower": v[1].tolist(), "wilson_upper": v[2].tolist()}
           for k, v in meas.items()},
        "fit": {
            "method": "multinomial MLE, t_inf = 0",
            "params": dict(zip(PARAM_NAMES, fit.params.tolist())),
            "per_clifford": {k: {"value": v, "lower": lo, "upper": hi}
                             for k, (v, lo, hi) in fit.per_clifford().items()},
            "deviance": fit.deviance,
            "dof": fit.dof,
            "n_boot": len(fit.boot),
            "band_percentiles": list(BAND),
        },
    }
    json_path, txt_path = directory / f"{RESULT_NAME}.json", directory / f"{RESULT_NAME}.txt"
    json_path.write_text(json.dumps(data, indent=2) + "\n")
    txt_path.write_text(format_xdetect_rb(fit, rids))
    return json_path, txt_path
