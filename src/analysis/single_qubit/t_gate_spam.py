"""Prior single-ion, basis-state SPAM reference for the logical T-gate panel.

Pool bright-to-dark readout errors for the three negative-m readout settings
used by RID 111199, conditioned on passing the preparation/erasure check.
The fidelity panel displays the complement of that conditional error probability.
This is a basis-state calibration reference, not an identity-process control:
SPAM uses its optical-pumping default whereas the T run requests sideband cooling.
"""

from datetime import datetime, timezone

import numpy as np

from src.analysis.calibrations.spam_erasure import analyze_spam_erasure
from src.analysis.single_qubit.t_gate import wilson_score_interval
from src.data.loader import load_experiment

DEFAULT_SPAM_RID = 110392


def analyze_t_gate_spam_reference(
    spam_rid=DEFAULT_SPAM_RID,
    t_gate_rid=111199,
    figure_id="main.fig_logical_clifford_rb",
):
    """Return matched pooled counts, Wilson bounds, and acquisition provenance."""
    spam_run = load_experiment(spam_rid, figure_id=figure_id, sort_by_axis=False)
    t_run = load_experiment(t_gate_rid, figure_id=figure_id)
    if spam_run.start_time is None or t_run.start_time is None:
        raise ValueError("Acquisition timestamps are required for the SPAM reference")
    if spam_run.start_time >= t_run.start_time:
        raise ValueError("The SPAM reference must precede the T-gate acquisition")
    calibration = analyze_spam_erasure(spam_run)
    if calibration.num_ions != 1:
        raise ValueError("The single-ion T gate requires a single-ion SPAM reference")
    states = sorted(np.unique(t_run.axes["axis_1"]).astype(int).tolist())
    points = [p for p in calibration.points
              if p["qubit_state"] in states and p["prepared_state"] == p["qubit_state"]]
    if {p["qubit_state"] for p in points} != set(states):
        raise ValueError("SPAM calibration does not cover every T-gate readout setting")
    correct_float = np.array([p["p_1"] * p["n_accepted"] for p in points])
    if not np.allclose(correct_float, np.rint(correct_float), rtol=0, atol=1e-7):
        raise ValueError("SPAM outcomes must reconstruct integer counts")
    correct = int(np.rint(correct_float).sum())
    total_trials = sum(p["n_trials"] for p in points)
    trials = sum(p["n_accepted"] for p in points)
    dark_float = np.array([p["p_0"] * p["n_accepted"] for p in points])
    if not np.allclose(dark_float, np.rint(dark_float), rtol=0, atol=1e-7):
        raise ValueError("Dark outcomes must reconstruct integer counts")
    dark = int(np.rint(dark_float).sum())
    if correct + dark != trials:
        raise ValueError("Accepted single-ion outcomes must be bright or dark")
    dark_lower, dark_upper = wilson_score_interval(dark, trials)
    lower, upper = 1.0 - dark_upper, 1.0 - dark_lower
    return {
        "spam_rid": spam_rid,
        "t_gate_rid": t_gate_rid,
        "spam_start_utc": datetime.fromtimestamp(spam_run.start_time, timezone.utc).isoformat(),
        "t_gate_start_utc": datetime.fromtimestamp(t_run.start_time, timezone.utc).isoformat(),
        "readout_states": states,
        "correct": correct,
        "trials": trials,
        "total_trials": total_trials,
        "rejected": total_trials - trials,
        "dark": dark,
        "dark_probability": dark / trials,
        "dark_lower": float(dark_lower),
        "dark_upper": float(dark_upper),
        "fidelity": correct / trials,
        "lower": float(lower),
        "upper": float(upper),
        "interval": "1-sigma Wilson score, z=1",
        "definition": "P(dark | preparation/erasure check passed, prepared_state=qubit_state), pooled over the three T-gate readout settings. The fidelity-axis line and band show 1-P(dark), with the Wilson error interval complemented.",
        "interpretation": "Basis-state SPAM reference, not an identity-process control or a SPAM correction. The calibration uses the optical-pumping default; the T run requests sideband cooling. Rejected preparations are excluded from this readout reference.",
    }
