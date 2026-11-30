#!/usr/bin/env python3
"""LaTeX table of the logical Bell-state error budget (results/bell_state_budget_table.tex).

Rows come from src.analysis.error_budget.bell_budget.bell_state_budget, the Bell budget evaluated at the mean loop time of the
raw and detected acquisitions (47.43 us), except the transverse-field (spin-flip) row, which is computed here from
the pooled spin-flip rate (src.analysis.calibrations.spin_flip_rate.spin_flip_fit) over the storage time of the Bell
sequence, with the error shares of src/analysis/error_budget/spin_flip_rows.py. The measured Bell-state errors are computed by
src.analysis.error_budget.bell_budget.measured_bell_benchmark. Values in units of 1e-4; uncertainties are added linearly in the
total, as in the manuscript.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.error_budget.bell_budget import bell_state_budget, measured_bell_benchmark  # noqa: E402
from src.analysis.error_budget.spin_flip_rows import BELL_STORAGE_S, spin_flip_errors  # noqa: E402
from src.analysis.calibrations.spin_flip_rate import spin_flip_fit  # noqa: E402

cell = runpy.run_path(str(ROOT / "scripts/make_ssb_budget_table.py"), run_name="table_format")["cell"]

STAGES = ("raw", "error_corrected", "error_detected")

ROWS = {  # budget key -> manuscript row label; "spin_flips" is computed below
    "quadrupole_spam": "729 nm preparation and readout",
    "raman_beam_noise": r"Raman $\hat J_z^2$ pulse-area noise",
    "spin_dephasing": "Spin dephasing",
    "d52_decay": r"$D_{5/2}$ decay during gate",
    "spin_flips": "Transverse magnetic-field noise (spin flips)",
    "heating": "COM motional heating",
    "spectator_modes": r"Axial spectator Debye--Waller noise",
    "oold": r"Beyond-Lamb--Dicke effects",
    "scattering_loss": r"Raman scattering out of $D_{5/2}$",
    "d52_returns": r"Scattering returns to $D_{5/2}$",
    "unequal_illumination": "Unequal beam illumination",
    "displacement": "Displacement noise (beam-path vibration)",
    "mode_drift": "Mode-frequency drift",
    "rf_control": "RF-detuning preparation/readout error",
}


def stage(value, uncertainty):
    """Convert a {infidelity, uncertainty} scenario to the {value, low, high} form of the SSB table formatter."""
    if value is None:
        return None
    lo, hi = (uncertainty if isinstance(uncertainty, list) else (uncertainty, uncertainty)) if uncertainty else (0, 0)
    return dict(value=value, low=value - lo if uncertainty else None, high=value + hi if uncertainty else None)


def main():
    budget = bell_state_budget()
    if abs(budget["timing"]["storage_s"] - BELL_STORAGE_S) > 1e-9:
        raise ValueError("Bell storage time differs from the one the spin-flip shares were computed for")
    components = {c["key"]: c["scenarios"] for c in budget["components"]}
    fit = spin_flip_fit()
    flips = spin_flip_errors(fit["gamma"], fit["gamma_total_error"], BELL_STORAGE_S, "bell")
    rows, totals = [], {s: [0.0, 0.0, 0.0] for s in STAGES}
    for key, label in ROWS.items():
        cells = []
        for s in STAGES:
            if key == "spin_flips":
                value, low, high = flips[s]
                lo, hi = value - low, high - value
            else:
                scenario = components[key][s]
                value, unc = scenario["infidelity"], scenario["uncertainty"]
                lo, hi = (unc if isinstance(unc, list) else (unc, unc)) if unc else (0.0, 0.0)
            totals[s][0] += value; totals[s][1] += lo; totals[s][2] += hi
            cells.append(cell(dict(value=value, low=value - lo if (lo or hi) else None,
                                   high=value + hi if (lo or hi) else None)))
        rows.append(f"{label}\n & " + " & ".join(cells) + r" \\")
    measured = measured_bell_benchmark()["scenarios"]
    total = " & ".join(cell(dict(value=v, low=v - lo, high=v + hi)) for v, lo, hi in totals.values())
    meas = " & ".join(cell(stage(measured[s]["infidelity"], measured[s]["uncertainty"])) for s in STAGES)
    lines = [r"\begin{table*}[htbp]", r"\centering", r"\label{tab:supplement-bell-state-budget}",
             r"\begin{tabular}{lccc}", r"\toprule",
             "Error source\n & Uncorrected ($\\times 10^{-4}$)\n & Ideal correction ($\\times 10^{-4}$)\n"
             " & Error detection ($\\times 10^{-4}$) \\\\", r"\midrule", *rows, r"\midrule",
             f"Predicted total\n & {total} \\\\", f"Measured Bell-state error\n & {meas} \\\\",
             r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out = ROOT / "results/bell_state_budget_table.tex"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())
    print("totals x1e-4:", {s: [round(x * 1e4, 4) for x in v] for s, v in totals.items()})


if __name__ == "__main__":
    main()
