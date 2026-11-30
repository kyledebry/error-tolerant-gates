"""Logical-gate Bell fidelity vs a random-phase mid-gate COM displacement, with QEC recovery off/on.

Kick scan of 2026-10-22 (ARTIQ ``LogicalGateQEC`` with ``kick_enable``, runs ``SCAN_RIDS``): the
RF-electrode tickle displaces the axial COM mode by |alpha| (pulse ``kick_time``) in loop 1 of the gate, with a uniformly
random phase per shot that the recovery never sees; the inverse kick follows the gate. Recovery
(``recovery_on``) is SWAP_INNER (+-3/2 <-> +-1/2) followed by the two-tone Raman U,P,U,P,
re-optimised before each of the three blocks.

Treatments (erasure detection, recovery): raw (off, off), corrected (off, on), detected (on, off)
and detected_corrected (on, on). Fidelities: the joint MLE of
``power_sweep.fit_phase_drift`` over all kick durations (population counts pooled
over runs, parity counts per run with a free fringe phase per parity run; detected treatments
with the Bell coherence bound), with 68.27% parametric-bootstrap intervals. Recovery-on points
that ndscan retried after an RTIO underflow pool the aborted attempt's shots, so their channel
counts are fractional; they enter at the nominal trial count. Erasure fractions come from the
detection-on runs.

|alpha| per us of kick = fitted |alpha| / tickle_time of the return-phase scan RID 113477
(same tickle amplitude, linear in pulse time). Runs of the scan not used: 113562 (ion lost), 113563 (aborted),
113578, 113589.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.data.disk_cache import disk_cached
from src.analysis.error_injection.power_sweep import DriftCounts, DriftFit, fit_phase_drift
from src.analysis.error_injection.qec_runs import (
    PHASE_AXIS,
    PREFIX,
    RECOVERY_AXIS,
    pooled_even_population,
    pooled_parity_amplitude,
)
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

FIGURE_ID = "main.fig_logical_entangling_gate"

SCAN_RIDS = (113559, 113560, 113561, 113574, 113575, 113576, 113577, 113585, 113586, 113587, 113588)
ALPHA_RID = 113477
TICKLE_PREFIX = "tickle_axial.TickleAxialKick."
KICK_AXIS = PREFIX + "kick_time"
KICK_SETTINGS = ("kick_center", "kick_inverse_start", "kick_slot", "kick_return_offset", "e1_swap", "order")
# treatment -> (erasure detection, recovery_on)
TREATMENTS = {"raw": (False, 0), "corrected": (False, 1), "detected": (True, 0), "detected_corrected": (True, 1)}


@dataclass
class KickSweepResult:
    """Pooled fidelity per kick duration and treatment, and erasure for the detection-on treatments."""

    rids: Tuple[int, ...]
    kick_time_us: np.ndarray
    alpha_per_us: float
    alpha_per_us_err: float
    fidelity: Dict[str, np.ndarray]
    fidelity_err: Dict[str, np.ndarray]
    erasure: Dict[str, np.ndarray]
    erasure_err: Dict[str, np.ndarray]
    fidelity_err_minus: Dict[str, np.ndarray] = field(default_factory=dict)
    fidelity_err_plus: Dict[str, np.ndarray] = field(default_factory=dict)
    fits: Dict[str, DriftFit] = field(default_factory=dict)

    @property
    def alpha(self) -> np.ndarray:
        return self.kick_time_us * self.alpha_per_us

    def fidelity_yerr(self, treatment: str, *, infidelity: bool = False) -> np.ndarray:
        lower = self.fidelity_err_minus.get(treatment, self.fidelity_err[treatment])
        upper = self.fidelity_err_plus.get(treatment, self.fidelity_err[treatment])
        return np.array([upper, lower] if infidelity else [lower, upper])


def kick_settings(runs: Sequence[NDScanRun]) -> Dict[str, object]:
    """Kick timing/phase settings shared by all runs (raises if they differ or the kick is off)."""
    settings = None
    for run in runs:
        if not run.params[PREFIX + "kick_enable"]:
            raise ValueError(f"RID {run.rid} has the kick disabled")
        s = {k: run.params[PREFIX + k] for k in KICK_SETTINGS}
        if settings is not None and s != settings:
            raise ValueError(f"RID {run.rid} kick settings {s} differ from {settings}")
        settings = s
    return settings


def kick_time_us(run: NDScanRun) -> np.ndarray:
    return np.round(np.asarray(run.axes[KICK_AXIS], dtype=float) * 1e6, 3)


def kick_point(runs: Sequence[NDScanRun], kick_us: float, detect: bool, recovery: int) -> Dict[str, float]:
    """Pooled fidelity (and erasure, if detecting) at one kick duration and recovery setting."""
    sel = [r for r in runs if bool(r.params[PREFIX + "detect_erasures"]) == detect]
    masks = [np.isclose(kick_time_us(r), kick_us) & (r.axes[RECOVERY_AXIS] == recovery) for r in sel]
    pops = [(r, m) for r, m in zip(sel, masks) if not r.params[PREFIX + "scan_analysis_phase"]]
    pars = [(r, m) for r, m in zip(sel, masks) if r.params[PREFIX + "scan_analysis_phase"]]
    p, p_err = pooled_even_population(*zip(*pops))
    a, a_err = pooled_parity_amplitude(*zip(*pars))
    out = {"fidelity": (p + a) / 2, "fidelity_err": float(np.hypot(p_err, a_err)) / 2}
    if detect:
        erased = sum(float(np.sum(r.channels["Erasure"][m])) * r.params[PREFIX + "trials"] for r, m in zip(sel, masks))
        trials = sum(int(m.sum()) * r.params[PREFIX + "trials"] for r, m in zip(sel, masks))
        e = erased / trials
        out.update(erasure=e, erasure_err=float(np.sqrt(e * (1 - e) / trials)))
    return out


def alpha_per_us(run: NDScanRun) -> Tuple[float, float]:
    """|alpha| per us of tickle pulse from the archived return-phase fit."""
    t_us = float(run.params[TICKLE_PREFIX + "tickle_time"]) * 1e6
    return float(run.analysis_results["alpha"]) / t_us, float(run.analysis_results["alpha_err"]) / t_us


def _accepted_counts(run: NDScanRun, mask: np.ndarray) -> np.ndarray:
    """(k_0, k_1, k_2) of the accepted shots at the masked points."""
    accepted = run.params[PREFIX + "trials"] * (1 - run.channels["Erasure"][mask])
    return np.stack([run.channels[c][mask] * accepted for c in ("P_0", "P_1", "P_2")], axis=-1)


def kick_counts(runs: Sequence[NDScanRun], kicks: np.ndarray, detect: bool, recovery: int) -> DriftCounts:
    """Population counts pooled per kick duration and parity counts per (kick, parity run, phase)."""
    sel = [r for r in runs if bool(r.params[PREFIX + "detect_erasures"]) == detect]
    pops = [r for r in sel if not r.params[PREFIX + "scan_analysis_phase"]]
    pars = [r for r in sel if r.params[PREFIX + "scan_analysis_phase"]]
    population = np.zeros((len(kicks), 3))
    rows = []
    for i, t in enumerate(kicks):
        for run in pops:
            population[i] += _accepted_counts(run, _mask(run, t, recovery)).sum(axis=0)
        for j, run in enumerate(pars):
            m = _mask(run, t, recovery)
            rows += [(i, j, x, k[0] + k[2], k.sum()) for x, k in zip(run.axes[PHASE_AXIS][m], _accepted_counts(run, m))]
    i, j, x, k, n = np.array(rows, dtype=float).T
    return DriftCounts(population, i.astype(int), j.astype(int), x, k, n, len(pars))


def _mask(run: NDScanRun, kick_us: float, recovery: int) -> np.ndarray:
    return np.isclose(kick_time_us(run), kick_us) & (run.axes[RECOVERY_AXIS] == recovery)


@disk_cached()
def analyze_kick_sweep(rids: Sequence[int] = SCAN_RIDS, figure_id: Optional[str] = FIGURE_ID, *,
                       n_boot: int = 1000, seed: Optional[int] = 42) -> KickSweepResult:
    runs = [load_experiment(rid, figure_id=figure_id) for rid in rids]
    kick_settings(runs)
    rate, rate_err = alpha_per_us(load_experiment(ALPHA_RID, figure_id=figure_id))
    kicks = np.unique(np.concatenate([kick_time_us(r) for r in runs]))
    fid, minus, plus = {}, {}, {}
    fits: Dict[str, DriftFit] = {}
    era = {k: np.empty(len(kicks)) for k, (det, _) in TREATMENTS.items() if det}
    era_err = {k: np.empty(len(kicks)) for k in era}
    for t, (name, (detect, rec)) in enumerate(TREATMENTS.items()):
        fit = fit_phase_drift(kick_counts(runs, kicks, detect, rec), bound=detect, n_boot=n_boot,
                              seed=None if seed is None else seed + t)
        fits[name] = fit
        fid[name], minus[name], plus[name] = fit.fidelity, fit.err_minus, fit.err_plus
        if detect:
            for i, k in enumerate(kicks):
                point = kick_point(runs, k, detect, rec)
                era[name][i], era_err[name][i] = point["erasure"], point["erasure_err"]
    sym = {k: (minus[k] + plus[k]) / 2 for k in TREATMENTS}
    return KickSweepResult(tuple(rids), kicks, rate, rate_err, fid, sym, era, era_err, minus, plus, fits)
