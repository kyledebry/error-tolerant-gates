"""Pool repeated ndscan points as integer counts.

ndscan scans with ``num_repeats > 1`` (or refining scans) record each repeat as its own
point, with fractions over ``trials`` shots. Fitting those points separately, with errors
computed from each repeat's own fraction, overweights repeats that happened to see zero or
all events. ``pool_counts`` converts each repeat back to counts and sums them per scan value.

Erasure is a fraction of all shots. Other channels of erasure-detecting experiments
(P_0, P_1, P_2, ...) are fractions of the shots that passed detection, so their shot count
per repeat is ``trials * (1 - erasure)``.
"""

from dataclasses import dataclass

import numpy as np

from src.data.ndscan_parser import NDScanRun


@dataclass
class PooledChannel:
    x: np.ndarray       # unique scan values (ascending)
    k: np.ndarray       # pooled counts
    n: np.ndarray       # pooled shots
    p: np.ndarray       # k / n (nan where n == 0)
    err: np.ndarray     # binomial 1σ from the Jeffreys-regularised fraction (finite at 0 and 1)


def run_trials(run: NDScanRun) -> float:
    """Shots per scan point from the run's ``*.trials`` parameter."""
    keys = [k for k in run.params if k.endswith(".trials")]
    if not keys:
        raise KeyError(f"Run {run.rid} has no trials parameter")
    values = {float(run.params[k]) for k in keys}
    if len(values) != 1:
        raise ValueError(f"Run {run.rid} has conflicting trials parameters: {keys}")
    return values.pop()


def binomial_error(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    p = (np.asarray(k, float) + 0.5) / (np.asarray(n, float) + 1.0)
    return np.sqrt(p * (1 - p) / np.maximum(n, 1.0))


def pool_counts(run: NDScanRun, channel: str, axis: str = "axis_0") -> PooledChannel:
    """Pool repeated scan points of ``channel`` (see module docstring)."""
    trials = run_trials(run)
    x = np.asarray(run.axes[axis], float)
    y = np.asarray(run.channels[channel], float)
    if channel == "Erasure" or "Erasure" not in run.channels:
        shots = np.full_like(y, trials)
    else:
        shots = np.round(trials * (1.0 - np.asarray(run.channels["Erasure"], float)))
    ok = np.isfinite(y) & np.isfinite(x)
    x, y, shots = x[ok], y[ok], shots[ok]
    counts = np.round(y * shots)
    ux = np.unique(x)
    k = np.array([counts[x == v].sum() for v in ux])
    n = np.array([shots[x == v].sum() for v in ux], float)
    p = np.divide(k, n, out=np.full(len(ux), np.nan), where=n > 0)
    return PooledChannel(ux, k, n, p, binomial_error(k, n))
