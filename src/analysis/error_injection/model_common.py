"""Shared parts of the logical-gate noise models (``kick_model``, ``power_model``):
the measured error-detected Bell fidelity, the counting-statistics resample of a LogicalGateQEC run for the
parametric bootstrap, the bootstrap size and the 16th-84th percentile band.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Tuple

import numpy as np

from src.analysis.error_injection.qec_runs import (
    PREFIX,
)
from src.data.ndscan_parser import NDScanRun


N_BOOT = 1000
BAND = (15.87, 84.13)


def load_error_budget_detected_fidelity() -> Tuple[float, float, float]:
    """Measured error-detected Bell fidelity and its (+, -) errors (RIDs 112971, 112965/112968).

    Joint maximum-likelihood fit of src.analysis.error_budget.bell_budget.detected_bell_fidelity.
    """
    from src.analysis.error_budget.bell_budget import detected_bell_fidelity

    return detected_bell_fidelity()


def resample(run: NDScanRun, rng: np.random.Generator) -> NDScanRun:
    """Counting-statistics resample: erasures ~ Bin(trials, E), (P_0, P_1, P_2) ~ Mult(accepted)."""
    n = int(run.params[PREFIX + "trials"])
    ch = run.channels
    erased = rng.binomial(n, ch["Erasure"])
    p = np.stack([ch["P_0"], ch["P_1"], ch["P_2"]], axis=-1)
    accepted = n - erased
    counts = rng.multinomial(accepted, p / p.sum(axis=-1, keepdims=True)) / accepted[:, None]
    return replace(run, channels=dict(
        ch, Erasure=erased / n, P_0=counts[:, 0], P_1=counts[:, 1], P_2=counts[:, 2],
        Parity=counts[:, 0] - counts[:, 1] + counts[:, 2],
    ))
