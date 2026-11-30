"""Pooled estimators for LogicalGateQEC runs (ARTIQ ``LogicalGateQEC``).

``pooled_even_population``: mean P_0 + P_2 over the selected points of several runs and its binomial error on the
kept shots. ``pooled_parity_amplitude``: amplitude A of a fixed-frequency parity fringe through the analysis
phases (unweighted least squares, ``fit_fringe``), pooled over runs. Errors are counting statistics only.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from src.data.ndscan_parser import NDScanRun


PREFIX = "logical_gate_qec.LogicalGateQEC."
RECOVERY_AXIS = PREFIX + "recovery_on"
PHASE_AXIS = PREFIX + "analysis_phase"


def pooled_even_population(runs: Sequence[NDScanRun], masks: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Mean P_0 + P_2 over the masked points and its binomial error on the kept shots."""
    values, kept = [], []
    for run, m in zip(runs, masks):
        values.extend(run.channels["P_0"][m] + run.channels["P_2"][m])
        # P_i are fractions of the accepted shots (all shots without erasure detection).
        erasure = run.channels.get("Erasure", np.zeros(len(m)))[m]
        kept.extend(run.params[PREFIX + "trials"] * (1 - erasure))
    p, n = np.asarray(values), np.asarray(kept, dtype=float)
    return float(p.mean()), float(np.sqrt(np.sum(p * (1 - p) / n)) / len(p))


def pooled_parity_amplitude(runs: Sequence[NDScanRun], masks: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Amplitude of a one-period-per-turn parity fringe fitted to the masked phase points."""
    phase, parity, err = [], [], []
    for run, m in zip(runs, masks):
        phase.extend(run.axes[PHASE_AXIS][m])
        parity.extend(run.parity[m])
        err.extend(run.parity_err[m])
    amp, amp_err, _ = fit_fringe(phase, parity, err)
    return amp, amp_err


def fit_fringe(phase, parity, parity_err) -> Tuple[float, float, float]:
    """Fit c0 + A cos 2 pi (x - x_max) (x in turns); returns A, its counting error, and x_max."""
    # Unweighted: per-point binomial weights favour |parity| ~ 1 and bias A upward.
    phase, parity, parity_err = (np.asarray(v, dtype=float) for v in (phase, parity, parity_err))
    M = np.c_[np.ones(len(phase)), np.cos(2 * np.pi * phase), np.sin(2 * np.pi * phase)]
    pinv = np.linalg.pinv(M)
    coef = pinv @ parity
    cov = (pinv * np.square(parity_err)) @ pinv.T
    amp = float(np.hypot(coef[1], coef[2]))
    g = np.array([0.0, coef[1], coef[2]]) / amp
    return amp, float(np.sqrt(g @ cov @ g)), float(np.arctan2(coef[2], coef[1]) / (2 * np.pi) % 1)
