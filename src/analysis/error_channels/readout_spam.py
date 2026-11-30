"""Transfer the measured 729-nm SPAM calibration to the Bell-state estimator.

Rejection and accepted-shot readout errors are kept separate. The estimate uses the
two-ion calibration RID 112428 (sideband cooled) at the gate's -5/2
preparation and qubit_state=0 readout, without pooling other Zeeman pairs.
"""

import numpy as np

from src.analysis.calibrations.spam_erasure import analyze_spam_erasure
from src.data.loader import load_experiment

CALIBRATION_RID = 112428
GATE_RIDS = (107615, 107616, 107669)


def bell_spam_errors(preparation_loss, bright_error, dark_error):
    """Forward the assignment response through F_Bell=(P_even+contrast)/2.

    bright_error and dark_error are per-ion misassignment probabilities.
    Identical independent readout on both ions gives
      P_even = 1 - b - d + b² + d²,
      contrast = (1 - b - d)².
    Rejected preparations are conservatively treated as orthogonal loss.
    QEC does not repair loss or classical readout; ideal detection removes loss.
    """
    loss, b, d = np.broadcast_arrays(preparation_loss, bright_error, dark_error)
    if any(np.any(~np.isfinite(x) | (x < 0) | (x > 1)) for x in (loss, b, d)):
        raise ValueError("SPAM probabilities must be finite and in [0,1]")
    readout = np.clip(1.5*(b+d) - b*b - d*d - b*d, 0, 1)
    raw = np.clip(loss + (1-loss)*readout, 0, 1)
    return dict(raw=raw, error_corrected=raw, error_detected=readout)


def _counts(point, num_ions):
    """Integer multinomial outcomes: rejected, zero/one/two bright ions."""
    accepted = point["n_accepted"]
    measured = np.array([point[f"p_{i}"] for i in range(3)])*accepted
    counts = np.rint(measured).astype(int)
    if not np.allclose(counts, measured, rtol=0, atol=1e-7):
        raise ValueError("SPAM probabilities do not reconstruct integer outcome counts")
    if counts.sum() != accepted or (num_ions == 1 and counts[2] != 0):
        raise ValueError("Invalid SPAM outcome counts")
    return np.r_[point["n_erased"], counts]


def _assignment_errors(counts_bright, counts_dark, num_ions):
    def bright_fraction(counts):
        return (counts[..., 2]+2*counts[..., 3])/(num_ions*counts[..., 1:].sum(axis=-1))
    return 1-bright_fraction(counts_bright), bright_fraction(counts_dark)


def summarize_gate_calibration(calibration, *, qubit_state=0, preparation_state=0,
                               n_boot=20000, seed=729):
    """Use matched calibration rows; bootstrap complete trials, preserving covariance."""
    if n_boot < 2:
        raise ValueError("Need at least two bootstrap samples for an uncertainty")
    if calibration.num_ions != 2:
        raise ValueError("The Bell budget uses the measured two-ion calibration")
    points = {p["prepared_state"]: p for p in calibration.points
              if p["qubit_state"] == qubit_state}
    if set(points) != set(range(6)):
        raise ValueError("Need all six prepared-state calibrations for the selected readout")
    bright = _counts(points[qubit_state], 2)
    dark = _counts(points[5-qubit_state], 2)
    prep = _counts(points[preparation_state], 2)
    b, d = _assignment_errors(bright, dark, 2)
    rejection = prep[0]/prep.sum()
    estimates = bell_spam_errors(rejection, b, d)

    rng = np.random.default_rng(seed)
    draws_b = rng.multinomial(bright.sum(), bright/bright.sum(), size=n_boot)
    draws_d = rng.multinomial(dark.sum(), dark/dark.sum(), size=n_boot)
    # Prep and bright/dark assignment use the same shots. Reuse those draws.
    if preparation_state == qubit_state:
        draws_p = draws_b
    elif preparation_state == 5-qubit_state:
        draws_p = draws_d
    else:
        draws_p = rng.multinomial(prep.sum(), prep/prep.sum(), size=n_boot)
    boot_b, boot_d = _assignment_errors(draws_b, draws_d, 2)
    boot = bell_spam_errors(draws_p[:, 0]/prep.sum(), boot_b, boot_d)
    keys = ("raw", "error_corrected", "error_detected")
    scenarios = {key: dict(infidelity=float(estimates[key]),
        uncertainty=float(np.std(boot[key], ddof=1)), kind="calibrated_estimate") for key in keys}
    return dict(source_rid=calibration.rid, qubit_state=qubit_state, preparation_state=preparation_state,
        counts=dict(preparation=prep.tolist(), bright=bright.tolist(), dark=dark.tolist()),
        preparation_rejection=dict(probability=float(rejection), count=int(prep[0]), trials=int(prep.sum())),
        conditional_assignment=dict(bright_to_dark_per_ion=float(b), dark_to_bright_per_ion=float(d)),
        scenarios=scenarios, bootstrap=dict(samples=n_boot, seed=seed))


def analyze_logical_gate_spam(*, figure_id=None, n_boot=20000) -> dict:
    """729-nm SPAM allocation of the Bell state from the two-ion calibration RID 112428."""
    for rid in GATE_RIDS:
        if int(load_experiment(rid, figure_id=figure_id).params["readout_erasures.ErasureSPAM.qubit_state"]) != 0:
            raise ValueError("SPAM transfer requires the recorded -5/2 gate preparation/readout")
    run = load_experiment(CALIBRATION_RID, figure_id=figure_id, sort_by_axis=False)
    return summarize_gate_calibration(analyze_spam_erasure(run), n_boot=n_boot)
