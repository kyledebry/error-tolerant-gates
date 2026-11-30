"""Measured raw SSB decay and independently calibrated SSB budget (SSB pool of 69 blocks, RIDs 147781-155626).

The component rows evaluate the SSB budget model at the SSB operating point (settings of the 69 blocks, the field and
RF checks taken during the data set and the independent physical calibrations): ``ssb_raman_rows``,
``ssb_motion_rows``, ``ssb_program_rows`` and the transverse-field row of ``spin_flip_rows``; the missed-flag row
is computed last from all others. No row is fitted to the measured SSB error.
"""
from datetime import datetime
from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares

from src.analysis.benchmarking.ssb_blocks import operating_calibrations
from src.analysis.benchmarking.ssb import FIG2_POOL, analyze_ssb, load_pool_blocks, quoted_fit

# Order of the budget rows.
ROW_ORDER = ("raman_intensity", "raman_illumination", "d52_returns", "scattering_loss", "line_field",
             "line_harmonics", "ion_splitting", "rf_over_rotation", "rf_offset", "transverse_field", "motion_thermal",
             "motion_heating", "motion_vibration", "motion_mode_drift", "spin_dephasing", "d52_decay",
             "spectator_modes", "missed_flags")
# Share of the inserted-gate exposure run with the RF pi time from the pulse-train calibration: every SSB block.
RF_TRAIN_EXPOSURE_FRACTION = 1.0
CALIBRATION_SCOPE = ("Settings of the 69 SSB blocks (20-26 Nov); field, RF-train, RF-carrier and motional-frequency "
                     "checks taken during the data set; scattering (13 and 18 Nov), D5/2 lifetime, spin echo (4 and 18 "
                     "Nov), Raman Rabi widths (18-19 Nov), spin flips (17-18 Nov), Zeeman splitting (15 Nov), detection "
                     "miss (18 Nov), COM and stretch thermometry, COM heating and beam-path interferometer records.")
QUALIFICATION = ("Isolated first-order allocations, each evaluated at the exposure-weighted operating point of the "
                 "blocks. Raman intensity noise and unequal illumination are separate one- and two-ion calibrations, "
                 "not a joint fit. 60 Hz, line harmonics and RF rows are replays of the block programs with the "
                 "deferred checks. COM motion uses isolated channels and excludes inter-gate motional memory and "
                 "RF-motion cross terms. No parameter is fitted to the measured SSB error.")


def fit_raw_counts(counts, gates):
    """Binomial ML for correct/attempted counts at the inserted-gate counts ``gates``, parameterized by log(A), log(F)."""
    attempted, accepted, wrong = np.asarray(counts, float).T
    correct = accepted - wrong
    design = np.c_[np.ones(len(gates)), gates]
    def gradient(theta):
        logp = design @ theta
        p = np.exp(logp)
        return design.T @ ((attempted*p-correct)/(1-p))/attempted.sum()
    def hessian(theta):
        p = np.exp(design @ theta)
        weights = (attempted-correct)*p/(1-p)**2
        return (design.T*weights) @ design / attempted.sum()
    # The binomial log likelihood is concave in log(A), log(F): its score's
    # interior zero is the unique maximum, avoiding finite-difference fit jitter.
    fit = least_squares(gradient, np.log([.78,.94]), jac=hessian,
                        bounds=([-20,-20],[-1e-10,-1e-10]), gtol=1e-13,
                        ftol=1e-13, xtol=1e-13)
    if not fit.success or np.linalg.norm(gradient(fit.x)) > 1e-8:
        raise RuntimeError(f"Raw SSB fit failed: {fit.message}")
    return float(-np.expm1(fit.x[1]))


@lru_cache(maxsize=1)
def raw_ssb_result():
    """Unconditional correct-return decay; 68% block-bootstrap interval.

    Non-parametric resampling preserves each block's gate-count allocation and
    allows the measured acceptance to vary between blocks.
    """
    blocks = load_pool_blocks(pool=FIG2_POOL)
    gates = sorted({int(k[1:]) for b in blocks for k in b if k[:1] == "n" and k[1:].isdigit()})
    counts = np.array([[[b[f"n{n}"][k] for k in ("attempted", "accepted", "wrong")]
                        for n in gates] for b in blocks])
    error = fit_raw_counts(counts.sum(axis=0), gates)
    rng = np.random.default_rng(20261116)
    samples = [fit_raw_counts(counts[rng.integers(len(blocks), size=len(blocks))].sum(axis=0), gates)
               for _ in range(1000)]
    lo, hi = np.quantile(samples, [.15865, .84135])
    return dict(error=error, low=float(lo), high=float(hi), fidelity=1-error,
                fidelity_low=1-float(hi), fidelity_high=1-float(lo),
                model="P(correct and accepted | n_added) = A F_raw^n_added",
                interval="68.27% percentile interval from 1000 block bootstrap replicates")


def good_field_sweep(s):
    """FF-on 60 Hz check usable for the budget: a converged fit (chi2/dof < 3, amplitude error < 2 Hz)."""
    return s["mode"] == 1 and s["amplitude_err_hz"] < 2.0 and (s.get("dof", 1) <= 0 or s["chi2"] / s["dof"] < 3.0)


def ssb_field_inputs():
    """Field checks and per-block operating records of the SSB pool:
    for each block the last usable FF-on check started before it, weighted by the inserted-gate exposure."""
    data = operating_calibrations()
    sweeps = [s for s in data["field_sweeps"] if good_field_sweep(s)]
    operating = data["operating"]
    records = []
    for o in operating:
        available = [s for s in sweeps if datetime.fromisoformat(s["utc"]).timestamp() <= o["start"]]
        records.append((available[-1], o["exposure"]))
    return sweeps, records, operating


def stage(value, low=None, high=None, kind="estimate"):
    return dict(value=float(value), low=low, high=high, kind=kind)


# Rows whose uncertainties come from the same input and therefore add linearly before the quadrature sum.
CORRELATED = (("d52_returns", "scattering_loss"),)


def total(rows, name):
    """Sum of the central values; one-standard-deviation uncertainties added in quadrature, rows that share an input
    (CORRELATED) added linearly first. Low and high sides are combined separately."""
    used = [r for r in rows if r[name] is not None and r[name]["kind"] != "upper_bound"]
    if not used:
        return None
    group = {key: g for g in CORRELATED for key in g}
    down, up = {}, {}
    for r in used:
        v = r[name]; k = group.get(r["key"], (r["key"],))
        down[k] = down.get(k, 0.0)+(v["value"]-v["low"] if v["low"] is not None else 0.0)
        up[k] = up.get(k, 0.0)+(v["high"]-v["value"] if v["high"] is not None else 0.0)
    value = sum(r[name]["value"] for r in used)
    return stage(value, value-float(np.sqrt(sum(d*d for d in down.values()))),
                 value+float(np.sqrt(sum(u*u for u in up.values()))), "sum")


def component_rows():
    """The 18 budget rows in ``ROW_ORDER``; the missed-flag row from the total raw leakage of the other 17."""
    from src.analysis.error_budget.spin_flip_rows import ssb_row
    from src.analysis.error_budget.ssb_motion_rows import rows as motion_rows
    from src.analysis.error_budget.ssb_program_rows import missed_flags_row, sequence_rows
    from src.analysis.error_budget.ssb_raman_rows import rows as raman_rows

    rows = {**raman_rows(), **{r["key"]: r for r in motion_rows()}, **sequence_rows()}
    rows["transverse_field"] = ssb_row()
    rows["missed_flags"] = missed_flags_row(list(rows.values()))
    if set(rows) != set(ROW_ORDER):
        raise ValueError(f"budget rows differ from ROW_ORDER: {sorted(set(rows) ^ set(ROW_ORDER))}")
    return [rows[key] for key in ROW_ORDER]


def build_ssb_budget():
    """Isolated allocations at the SSB operating point and the measured raw/accepted SSB decays."""
    from src.analysis.error_budget.ssb_program_rows import line_field_estimate

    rows = component_rows()
    ssb = analyze_ssb(pool=FIG2_POOL)
    fit = quoted_fit(FIG2_POOL)
    raw = raw_ssb_result()
    result = dict(
        components=rows,
        groups=[dict(key="undetectable", title="Undetected errors"),
                dict(key="code_detected", title="Detectable errors")],
        benchmark=dict(key="benchmark", label="Measured SSB",
            raw=stage(raw["error"], raw["low"], raw["high"], "measurement"),
            detected=stage(fit["value"], fit["value"] - fit["sigma"], fit["value"] + fit["sigma"], kind="measurement"),
            basis=(f"{len(ssb.rids)} SSB blocks through RID {max(ssb.rids)}; two-offset estimator, "
                   "observed-information 1 sigma"), source=FIG2_POOL),
        prediction=dict(key="prediction", label="Combined estimate",
            raw=total(rows, "raw"), detected=total(rows, "detected"),
            basis="First-order sum of distinct isolated allocations. Uncertainty from calibration inputs and window sampling, rows added in quadrature (scattering loss and returns share one input and add linearly); model completeness is not included"),
        pool=dict(name=FIG2_POOL, blocks=len(ssb.rids), first_rid=min(ssb.rids),
                  last_rid=max(ssb.rids)),
        calibration_inputs=dict(field=line_field_estimate(ssb_field_inputs()), raw_ssb=raw,
            train_calibrated_exposure_fraction=RF_TRAIN_EXPOSURE_FRACTION),
        calibration_scope=CALIBRATION_SCOPE,
        notes=[QUALIFICATION,
            "Exactly one final double fluorescence check; deshelving repeats during deferred mid checks and at final readout. No mid-check fluorescence waits or RF detection-wait echo pair.",
            "Driven COM temperature and beyond-Lamb-Dicke error share one allocation. Heating, vibration, mode-frequency drift and spectator modes have separate rows.",
            "Mode-frequency precision uses the matched scans of the SSB pool. Vibration SEM quantifies window sampling conditional on the six interferometer records.",
            "Raman intensity and unequal illumination are separated using the single- and two-ion Rabi scans. Each row includes both light-shift and force errors.",
            "Missed flags use the 18 November measured single-ion fluorescence miss probability (14 missed ions in 2 x 39857 bright-ion trials), squared once at final readout assuming independent checks, and independent repeated deshelving failures. Its raw value is omitted to avoid counting the generating leakage twice.",
            "Lifetime (QuenchTest RID 106701), spin-echo dephasing (inverse-variance mean of RIDs 123873, 4 November, and 145979, 18 November) and vibration (the six interferometer displacement records) are fixed calibration runs named in the code, not matched in time to the SSB blocks. All exposure-dependent terms are recalculated at the SSB operating point.",
            "Raw measurement is a binomial correct-and-accepted/attempted decay, with 68.27% block-bootstrap interval. Raw/detected allocations are model estimates, not independently measured fidelities."])
    return result
