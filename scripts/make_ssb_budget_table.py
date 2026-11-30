#!/usr/bin/env python3
"""LaTeX table of the SSB error budget (results/ssb_error_budget_table.tex), from build_ssb_budget().

Layout follows the logical Bell-state budget table of the Supplementary Information. No caption is generated. Values in units of 1e-4 per
inserted entangling gate; uncertainties are one standard deviation of the calibration inputs, asymmetric only where the
two sides differ by 30 % or more (otherwise their mean). Entries below 1e-7 are printed as "< 0.001"; exact zeros as "0".
"""
import math
from decimal import ROUND_HALF_UP, Decimal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.error_budget.ssb_budget import build_ssb_budget  # noqa: E402

NAMES = {
    "d52_returns": r"Scattering returns to $D_{5/2}$",
    "line_field": r"60~Hz magnetic field",
    "line_harmonics": r"120 and 180~Hz magnetic field",
    "ion_splitting": r"Ion--ion Zeeman splitting",
    "rf_over_rotation": r"RF over-rotation",
    "rf_offset": r"RF common detuning",
    "transverse_field": r"Transverse field noise (spin flips)",
    "missed_flags": r"Missed erasure flags",
    "raman_intensity": r"Raman intensity noise",
    "raman_illumination": r"Unequal beam illumination",
    "scattering_loss": r"Raman scattering out of $D_{5/2}$",
    "motion_thermal": r"COM thermal occupation and beyond-Lamb--Dicke effects",
    "motion_heating": r"COM motional heating",
    "motion_vibration": r"Displacement noise (beam-path vibration)",
    "motion_mode_drift": r"Mode-frequency drift",
    "spin_dephasing": r"Spin dephasing",
    "d52_decay": r"$D_{5/2}$ decay during gate",
    "spectator_modes": r"Axial spectator Debye--Waller noise",
}


SYMMETRIC_RATIO = 1.3  # quote +a/-b as +-(a+b)/2 when the larger side is less than 30 % above the smaller


def digits(err):
    """Decimal places so the uncertainty shows two significant figures (one if its leading digit is 3 or more)."""
    if err <= 0:
        return 2
    exp = math.floor(math.log10(err)); lead = err / 10 ** exp
    return max(0, -(exp - (0 if lead >= 2.95 else 1)))


def cell(stage, unit=1e-4):
    if stage is None:
        return "---"
    v = stage["value"] / unit
    if v == 0:
        return "$0$"
    if v < 1e-3:
        return "$<0.001$"
    lo = None if stage["low"] is None else v - stage["low"] / unit
    hi = None if stage["high"] is None else stage["high"] / unit - v
    if lo is None or hi is None or (lo == 0 and hi == 0):
        return f"${v:.3g}$"
    d = digits(min(x for x in (lo, hi) if x > 0)) if (lo > 0 or hi > 0) else 2
    d = min(d, 4)
    f = lambda x: f"{x:.{d}f}"
    if f(lo) == f(hi):
        return f"${f(v)} \\pm {f(lo)}$"
    if lo > 0 and max(lo, hi) < SYMMETRIC_RATIO * min(lo, hi):
        sym = (lo + hi) / 2               # sides within 30 %: one symmetric uncertainty, their mean (halves round up)
        half_up = lambda x: str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
        return f"${half_up(v)} \\pm {half_up(sym)}$"
    return f"${f(v)}_{{-{f(lo)}}}^{{+{f(hi)}}}$"


def write_plain_budget(budget):
    """Write the full-precision ranges alongside the manuscript table."""
    def format_stage(stage):
        if stage is None:
            return "—"
        value, low, high = (stage[key] for key in ("value", "low", "high"))
        return f"{value:.8g}" if low is None else f"{value:.8g} ({low:.8g}–{high:.8g})"

    pool = budget["pool"]
    components = budget["components"]
    rows = [*components, budget["prediction"], budget["benchmark"]]
    lines = ["SSB error budget at the SSB operating point",
             f"{pool['blocks']} blocks through RID {pool['last_rid']}. Dimensionless per-gate error.",
             "Ranges propagate calibration uncertainties or window-sampling standard errors.",
             "", "| Source | Raw | Error detected |", "| --- | --- | --- |"]
    for row in rows:
        label = row["label"].replace("\n", " ")
        lines.append(f"| {label} | {format_stage(row['raw'])} | {format_stage(row['detected'])} |")
    lines.extend(("", "Calibration sources", ""))
    for row in components:
        label = row["label"].replace("\n", " ")
        lines.append(f"- {label} — {row['source']}. {row['basis']}")
    lines.extend(("", *budget["notes"]))
    (ROOT / "results/ssb_error_budget_results.txt").write_text("\n".join(lines) + "\n")


def main():
    b = build_ssb_budget(); rows = {r["key"]: r for r in b["components"]}
    missing = set(rows) - set(NAMES)
    if missing:
        raise ValueError(f"rows without a table name: {missing}")
    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\label{tab:supplement-ssb-budget}", r"\begin{tabular}{lcc}", r"\toprule",
             "Error source\n & Uncorrected ($\\times 10^{-4}$)\n & Error detection ($\\times 10^{-4}$) \\\\", r"\midrule"]
    for group in ("undetectable", "code_detected"):
        for key, name in NAMES.items():
            r = rows[key]
            if r["group"] == group:
                lines.append(f"{name}\n & {cell(r['raw'])} & {cell(r['detected'])} \\\\")
        if group == "undetectable":
            lines.append(r"\addlinespace")
    lines += [r"\midrule",
              f"Predicted total\n & {cell(b['prediction']['raw'])} & {cell(b['prediction']['detected'])} \\\\",
              f"Measured SSB error per gate\n & {cell(b['benchmark']['raw'])} & {cell(b['benchmark']['detected'])} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out = ROOT / "results/ssb_error_budget_table.tex"
    out.write_text("\n".join(lines) + "\n"); print(out.read_text())
    write_plain_budget(b)


if __name__ == "__main__":
    main()
