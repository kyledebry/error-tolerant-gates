"""Spin-flip rate of the two-ion D5/2 qudit from three-round dark-wait measurements (17-18 November 2026).

Each SpinFlipT1 run prepares both ions in m = +1/2, waits in the dark for one of three durations (``axis_0``, in s)
and counts, per shot that passed the three readout rounds (``channel_kept``), the ions found flipped
(``channel_flipped``). The three measurements A, B and C are four interleaved runs each:

* A: RIDs 142420, 142423, 142426, 142429 (17 November)
* B: RIDs 143720, 143723, 143726, 143731 (17 November)
* C: RIDs 145572, 145575, 145578, 145583 (18 November)

Per measurement and wait, the counts of all four runs are summed (ion samples = 2 x kept shots). A joint binomial
fit gives one spin-flip rate common to the three measurements with a separate readout floor for each.
"""
import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest, chi2 as chi2_distribution

from src.data.loader import fetch_experiment

MEASUREMENTS = {
    "A": (142420, 142423, 142426, 142429),
    "B": (143720, 143723, 143726, 143731),
    "C": (145572, 145575, 145578, 145583),
}
MODEL_DESCRIPTION = ("Common spin-flip rate, separate readout floors for the three interleaved three-round "
                     "measurements (A, B, C); no heating correction. The inconsistent first single-round "
                     "measurement is excluded.")


def spin_flip_counts(rids):
    """{wait (s): (flipped ions, ion samples)} summed over the SpinFlipT1 runs ``rids``."""
    totals = {}
    for rid in rids:
        with h5py.File(fetch_experiment(rid), "r") as f:
            prefix = f"datasets/ndscan.rid_{rid}.points."
            waits, flipped, kept = (f[prefix + name][:] for name in ("axis_0", "channel_flipped", "channel_kept"))
        for wait, k, n in zip(waits, flipped, kept):
            k0, n0 = totals.get(float(wait), (0, 0))
            totals[float(wait)] = (k0 + int(k), n0 + 2 * int(n))
    return dict(sorted(totals.items()))


def spin_flip_measurements():
    """Per-measurement point tables (A, B, C) reduced from the twelve runs."""
    out = []
    for label, rids in MEASUREMENTS.items():
        points = {str(t): dict(flipped=k, ion_samples=n, fraction=k / n) for t, (k, n) in spin_flip_counts(rids).items()}
        out.append(dict(name=f"Three-round readout ({label})", protocol=label, points=points, rids=list(rids)))
    return out


def _arrays(measurement):
    pts = sorted((float(t), p) for t, p in measurement["points"].items())
    return (np.array([t for t, _ in pts]), np.array([p["flipped"] for _, p in pts]),
            np.array([p["ion_samples"] for _, p in pts]))


def fit_pooled_spin_flips(measurements):
    """Joint binomial likelihood: common rate gamma, independent readout floor f0 per measurement.

    Dark fraction of measurement i at wait t: f0_i + gamma t. ``gamma_err_scaled`` multiplies the Fisher error by
    sqrt(chi2/dof) when chi2/dof > 1."""
    measurements = [dict(m) for m in measurements]
    arrays = [_arrays(m) for m in measurements]
    design = np.zeros((sum(len(a[0]) for a in arrays), len(arrays) + 1))
    offset = 0
    for i, a in enumerate(arrays):
        design[offset:offset + len(a[0]), i] = 1
        offset += len(a[0])
    t, k, n = (np.concatenate([a[j] for a in arrays]) for j in range(3))
    design[:, -1] = t

    def nll(theta):
        p = design @ theta
        if np.any((p <= 0) | (p >= 1)):
            return 1e15
        return -float(np.sum(k * np.log(p) + (n - k) * np.log1p(-p)) / n.sum())
    optimum = minimize(nll, [float(a[1].sum() / a[2].sum()) for a in arrays] + [.01], method="Nelder-Mead",
                       options=dict(xatol=1e-12, fatol=1e-12, maxiter=20000))
    if not optimum.success:
        raise RuntimeError(optimum.message)
    p = design @ optimum.x
    covariance = np.linalg.inv((design.T * (n / (p * (1 - p)))) @ design)
    chi2 = float(np.sum((k - n * p) ** 2 / (n * p * (1 - p))))
    dof = len(t) - len(optimum.x)
    for i, m in enumerate(measurements):
        m.update(f0=float(optimum.x[i]), gamma=float(optimum.x[-1]))
    return dict(gamma=float(optimum.x[-1]), gamma_err=float(np.sqrt(covariance[-1, -1])),
                gamma_err_scaled=float(np.sqrt(covariance[-1, -1] * max(chi2 / dof, 1))),
                chi2=chi2, dof=dof, p_value=float(chi2_distribution.sf(chi2, dof)), covariance=covariance.tolist(),
                measurements=measurements, rids=[rid for m in measurements for rid in m["rids"]],
                model_description=MODEL_DESCRIPTION)


def spin_flip_fit():
    """Pooled fit of the three measurements, with ``gamma_total_error`` (the scaled error) and the fit of each
    measurement alone under ``per_measurement``."""
    measurements = spin_flip_measurements()
    fit = fit_pooled_spin_flips(measurements)
    fit["gamma_total_error"] = fit["gamma_err_scaled"]
    fit["per_measurement"] = {m["protocol"]: fit_pooled_spin_flips([m]) for m in measurements}
    return fit


def load_spin_flip_data():
    """Pooled fit and, per measurement, the points with 68.27 % Wilson intervals."""
    result = spin_flip_fit()

    def pack(measurement):
        t, k, n = _arrays(measurement)
        intervals = [binomtest(int(ki), int(ni)).proportion_ci(confidence_level=0.682689492, method="wilson")
                     for ki, ni in zip(k, n)]
        return dict(fit=measurement, time_s=t, flipped=k, ion_samples=n, fraction=k / n,
                    low=np.array([ci.low for ci in intervals]), high=np.array([ci.high for ci in intervals]))
    return dict(fit=result, datasets=[pack(m) for m in result["measurements"]])


def spin_flip_curves(times, fit):
    """Total dark probability f0 + gamma t, and the readout floor f0."""
    readout = np.full_like(np.asarray(times, dtype=float), fit["f0"])
    return readout + fit["gamma"] * np.asarray(times), readout
