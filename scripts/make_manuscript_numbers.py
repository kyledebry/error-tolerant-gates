#!/usr/bin/env python3
"""Numbers quoted in the manuscript text, computed by the analysis functions of this repository.

Writes results/manuscript_numbers.json (one entry per quoted number: key, section, description, value with its
uncertainty or interval, units, the producing function and data set, and the value formatted as the manuscript
quotes it) and results/manuscript_numbers.md (the same as tables grouped by manuscript section).

Values come from the functions behind the figures and the two budget tables (same calls, same arguments, so the
on-disk analysis cache is shared with them). Uncertainties are one standard deviation unless an entry says
otherwise; ``low``/``high`` are the ends of an interval. Run with GATE_FIGURES_NO_JULIA=1 MPLBACKEND=Agg.
"""
from __future__ import annotations

import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIG2 = "main.fig_logical_entangling_gate"
FIG3 = "main.fig_logical_clifford_rb"
BELL_TABLE = "supplement.bell_state_budget_table"

SECTIONS = (
    "Abstract",
    "Introduction",
    "Logical Bell states",
    "Randomized benchmarking",
    "Correcting entangling-gate errors",
    "Universal single-qubit gates",
    "Discussion",
    "Methods: Entangling gate",
    "Methods: Local recovery",
    "Methods: Randomized benchmarking",
    "Methods: Error budget",
    "Supplementary: SSB error budget table",
    "Supplementary: Bell-state error budget",
    "Supplementary: Bell-state error budget table",
    "Supplementary: Ion spacing",
)

# ----------------------------------------------------------------------------------------------------------------
# Formatting

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
SYMMETRIC_RATIO = 1.3  # +a/-b quoted as one symmetric uncertainty (their mean) when the sides differ by < 30 %


def _round(x: float, d: int) -> str:
    """``x`` to ``d`` decimals, halves rounded away from zero."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def _decimals(err: float) -> int:
    """Decimals that show ``err`` with two significant digits, or one when its leading digit is 3 or more (the rule
    of the budget tables)."""
    if not err > 0:
        return 2
    exp = math.floor(math.log10(err))
    return max(0, -(exp - (0 if err / 10 ** exp >= 2.95 else 1)))


def _sig_decimals(x: float, sig: int) -> int:
    return 0 if x == 0 else max(0, sig - 1 - math.floor(math.log10(abs(x))))


def _paren(err: float, d: int) -> str:
    """Uncertainty in the parenthesis notation: last digits of the value, or a decimal number when it reaches 1."""
    if d > 0 and float(_round(err, d)) >= 1:
        return _round(err, d)
    return str(int(Decimal(repr(float(err))).scaleb(d).quantize(Decimal(1), rounding=ROUND_HALF_UP)))


def _scale(display: str, value: float):
    """(factor, suffix) of a display: '%', 'pp' (percentage points), 'e-4' style powers of ten, 'sci' (own power
    of ten) or a unit label."""
    if display == "%":
        return 100.0, "%"
    if display == "pp":
        return 100.0, " percentage points"
    if display == "sci":
        e = math.floor(math.log10(abs(value))) if value else 0
        return 10.0 ** -e, f" × 10{str(e).translate(_SUP)}" if e else ""
    m = re.fullmatch(r"e(-?\d+)", display)
    if m:
        return 10.0 ** -int(m.group(1)), f" × 10{m.group(1).translate(_SUP)}"
    return 1.0, (f" {display}" if display else "")


def format_value(value, err=None, low=None, high=None, display="", sig=3) -> str:
    """Manuscript-style string: 0.19(13) × 10⁻⁴, 6.3(2)%, 22.0(1.1) quanta/s, asymmetric as 99.8(+0.1/−0.2)%."""
    if value == 0 and not err and not high:
        return "0"
    f, suffix = _scale(display, value)
    v = value * f
    if err is None and low is not None and high is not None:
        lo, hi = (value - low) * f, (high - value) * f
        if lo > 0 and hi > 0 and max(lo, hi) < SYMMETRIC_RATIO * min(lo, hi):
            err = (value - low + high - value) / 2
        elif lo > 0 or hi > 0:
            d = min(_decimals(min(x for x in (lo, hi) if x > 0)), 6)
            return f"{_round(v, d)}(+{_round(hi, d)}/−{_round(lo, d)}){suffix}"
    if err is not None and err > 0:
        e = err * f
        d = min(_decimals(e), 8)
        return f"{_round(v, d)}({_paren(e, d)}){suffix}"
    return f"{_round(v, _sig_decimals(v, sig))}{suffix}"


# ----------------------------------------------------------------------------------------------------------------
# Collection

ENTRIES: list = []


def add(key, section, description, value, *, err=None, low=None, high=None, units="1", display="", sig=3,
        function, data, context=None, note=None):
    """Record one quoted number. ``value``, ``err``, ``low`` and ``high`` are in ``units`` ('1' for fractions);
    ``display`` sets how the manuscript string is written."""
    if section not in SECTIONS:
        raise ValueError(f"unknown section {section!r}")
    if any(e["key"] == key for e in ENTRIES):
        raise ValueError(f"duplicate key {key!r}")
    tofloat = lambda x: None if x is None else float(x)  # noqa: E731
    e = dict(key=key, section=section, context=context, description=description, value=float(value),
             uncertainty=tofloat(err), low=tofloat(low), high=tofloat(high), units=units,
             source=dict(function=function, data=data),
             manuscript=format_value(float(value), tofloat(err), tofloat(low), tofloat(high), display, sig))
    if err is None:
        del e["uncertainty"]
    if low is None:
        del e["low"], e["high"]
    if note:
        e["note"] = note
    ENTRIES.append(e)


def stage_bounds(stage):
    """(value, low, high) of a budget stage dict {value, low, high}."""
    return stage["value"], stage["low"], stage["high"]


def scenario_bounds(s):
    """(value, low, high) of a Bell-budget scenario {infidelity, uncertainty: number | [lo, hi] | None}."""
    v, u = s["infidelity"], s["uncertainty"]
    if not u:
        return v, None, None
    lo, hi = (u if isinstance(u, (list, tuple)) else (u, u))
    return v, v - lo, v + hi


# ----------------------------------------------------------------------------------------------------------------
# Symmetric stabilizer benchmarking, SLERB and the SSB budget


def ssb_numbers(budget):
    from src.analysis.error_budget.haar_ratio import haar_to_ssb_ratio
    from src.analysis.benchmarking.slerb import _acceptance_fit, analyze_slerb, gate_free_comparison
    from src.analysis.benchmarking.slerb_blocks import series_points
    from src.analysis.benchmarking.ssb import FIG2_POOL, _target_cells, analyze_ssb, fit_two_offset, quoted_fit
    from src.analysis.benchmarking.ssb_blocks import block_counts
    from src.analysis.error_budget.ssb_budget import raw_ssb_result

    ssb = analyze_ssb(pool=FIG2_POOL)
    fit = quoted_fit(FIG2_POOL)
    pool = f"SSB pool, {len(ssb.rids)} blocks, RIDs {min(ssb.rids)}-{max(ssb.rids)} (20-26 Nov 2026)"
    qf = "src.analysis.benchmarking.ssb.quoted_fit"
    r, sr = fit["value"], fit["sigma"]
    add("ssb_detected_error_abstract", "Abstract", "SSB error-detected (conditional) logical error per entangling "
        "gate, two-offset binomial maximum likelihood, observed-information 1σ", r, err=sr, display="e-5",
        function=qf, data=pool)
    add("ssb_detected_error", "Introduction", "SSB error-detected logical error per entangling gate", r, err=sr,
        display="e-4", function=qf, data=pool,
        context="also Randomized benchmarking; Discussion; Methods (SSB, Error budget); SSB budget table")
    every = fit_two_offset(_target_cells([block_counts(rid, every_point=True) for rid in ssb.rids]))
    add("ssb_detected_error_every_point", "Methods: Randomized benchmarking", "SSB error-detected logical error per "
        "entangling gate with every recorded scan point counted (including the point in progress when a block was "
        "ended early to recalibrate), same estimator", every["value"], err=every["sigma"], display="e-4",
        function="src.analysis.benchmarking.ssb.fit_two_offset on src.analysis.benchmarking.ssb_blocks.block_counts "
        "(every_point=True)", data=pool)
    add("ssb_detected_error_upper95", "Introduction", "SSB error per gate, one-sided 95 % upper bound "
        "(value + 1.645σ of the two-offset estimator)", ssb.upper_95, display="e-5", sig=1,
        function="src.analysis.benchmarking.ssb.analyze_ssb (upper_95)", data=pool)
    add("ssb_detected_error_upper95_methods", "Methods: Randomized benchmarking", "SSB error per gate, one-sided "
        "95 % upper bound", ssb.upper_95, display="e-4", sig=2,
        function="src.analysis.benchmarking.ssb.analyze_ssb (upper_95)", data=pool)
    add("ssb_fidelity", "Methods: Randomized benchmarking", "SSB fidelity per entangling gate F_SSB = 1 - r",
        1 - r, err=sr, display="%", function=qf, data=pool)
    rej, rej_err = 1 - ssb.acceptance_gamma, float(np.sqrt(ssb.acceptance_cov[1, 1]))
    sa = "src.analysis.benchmarking.ssb.analyze_ssb (acceptance fit A0 γ^n)"
    add("ssb_rejection_per_gate", "Randomized benchmarking", "SSB fraction of trials rejected (flagged) per "
        "inserted entangling gate, 1 − γ of the accepted-fraction fit", rej, err=rej_err, display="%",
        function=sa, data=pool, context="also Discussion ('6.3(2)% of trials are flagged')")
    add("ssb_rejection_per_gate_approx", "Randomized benchmarking", "Approximate erasure rejection per entangling "
        "gate", rej, display="%", sig=1, function=sa, data=pool,
        context="also Discussion ('about 6% per two-ion entangling gate')")
    conv = rej / (rej + r)
    conv_err = float(np.hypot(r * rej_err, rej * sr)) / (rej + r) ** 2
    add("erasure_conversion_fraction", "Discussion", "Fraction of gate errors converted to erasures, "
        "flagged / (flagged + undetected) per gate", conv, err=conv_err, display="%",
        function=f"{qf} and {sa}", data=pool)
    add("erasure_conversion_fraction_abstract", "Abstract", "Fraction of all errors flagged as erasures", conv,
        display="%", sig=4, function=f"{qf} and {sa}", data=pool)
    add("erasure_detected_over", "Discussion", "Fraction of all errors detected as erasures (lower bound quoted)",
        conv, err=conv_err, display="%", function=f"{qf} and {sa}", data=pool)
    raw = raw_ssb_result()
    rf = "src.analysis.error_budget.ssb_budget.raw_ssb_result"
    add("ssb_raw_error", "Methods: Randomized benchmarking", "SSB raw error per gate (decay of correct and accepted "
        "out of attempted; 68 % block-bootstrap interval)", raw["error"], low=raw["low"], high=raw["high"],
        display="%", function=rf, data=pool, context="also Methods: Error budget")
    attempted = sum(c.attempted for c in ssb.cells)
    accepted = sum(c.accepted for c in ssb.cells)
    add("ssb_attempted_trials", "Methods: Randomized benchmarking", "SSB trial attempts (all gate counts)",
        attempted / 1e6, units="million trials", display="million", sig=2,
        function="src.analysis.benchmarking.ssb.analyze_ssb (cells)", data=pool)
    add("ssb_accepted_trials", "Methods: Randomized benchmarking", "SSB accepted trials", accepted / 1e6,
        units="million trials", display="million", sig=2,
        function="src.analysis.benchmarking.ssb.analyze_ssb (cells)", data=pool)

    # SLERB
    sl = analyze_slerb()
    sdata = (f"SLERB series, {sl.n_blocks} blocks, RIDs {sl.rids[0]}-{sl.rids[-1]} (17-18 Nov 2026); "
             "68 % block-bootstrap interval")
    lo, hi = sl.fit.eps_2q_interval
    for key, section in (("slerb_error", "Randomized benchmarking"),
                         ("slerb_error_methods", "Methods: Randomized benchmarking")):
        add(key, section, "SLERB error-detected infidelity per entangling gate (inversion counted)",
            sl.fit.eps_2q, low=lo, high=hi, display="e-4",
            function="src.analysis.benchmarking.slerb.analyze_slerb (fit.eps_2q)", data=sdata)
    # Rejection per gate: 1 - rho of the accepted-fraction fit c rho^gates; interval from resampling whole blocks.
    points = series_points(sl.series)
    by_block = {}
    for p in points:
        by_block.setdefault(p["rid"], []).append(p)
    blocks = sorted(by_block)

    def rho(sample):
        ls = sorted({q["l"] for q in sample})
        att = np.array([sum(q["attempted"] for q in sample if q["l"] == l) for l in ls], float)
        acc = np.array([sum(q["accepted"] for q in sample if q["l"] == l) for l in ls], float)
        gat = np.array([sum(q["gates_attempted"] for q in sample if q["l"] == l) for l in ls], float) / att
        return _acceptance_fit(gat, acc, att)[1]
    rng = np.random.default_rng(20261111)
    boot = [rho([q for i in rng.integers(0, len(blocks), len(blocks)) for q in by_block[blocks[i]]])
            for _ in range(400)]
    r_lo, r_hi = np.percentile(1 - np.array(boot), [15.865, 84.135])
    slrej = 1 - sl.acceptance_fit[1]
    sfun = "src.analysis.benchmarking.slerb.analyze_slerb (acceptance_fit); interval: 400 block resamples"
    add("slerb_rejection_per_gate", "Randomized benchmarking", "SLERB fraction rejected per entangling gate, "
        "1 − ρ of the accepted-fraction fit c ρ^gates", slrej, low=r_lo, high=r_hi, display="%", function=sfun,
        data=sdata)
    add("slerb_erasure_fraction_methods", "Methods: Randomized benchmarking", "SLERB erasure fraction per gate",
        slrej, display="%", sig=2, function=sfun, data=sdata)
    gf = gate_free_comparison()
    gfun = "src.analysis.benchmarking.slerb.gate_free_comparison"
    gdata = "gate-free comparison runs taken between the SLERB blocks (data/inputs/slerb_selection.json)"
    add("slerb_gate_free_error", "Randomized benchmarking", "Undetected error per gate-free slot (one RF pulse "
        "and one leakage check, no entangling gate)", gf["wrong_per_unit"], err=gf["wrong_per_unit_err"],
        display="e-4", function=gfun, data=gdata)
    add("slerb_gate_free_error_methods", "Methods: Randomized benchmarking", "Undetected error per gate-free slot",
        gf["wrong_per_unit"], err=gf["wrong_per_unit_err"], display="e-4", function=gfun, data=gdata)
    add("slerb_attempted_trials", "Methods: Randomized benchmarking", "SLERB attempted trials",
        sum(c.attempted for c in sl.cells), units="trials", display="trials", sig=4,
        function="src.analysis.benchmarking.slerb.analyze_slerb (cells)", data=sdata)
    add("slerb_accepted_trials", "Methods: Randomized benchmarking", "SLERB accepted trials", sl.accepted / 1e3,
        units="thousand trials", display="thousand", sig=3,
        function="src.analysis.benchmarking.slerb.analyze_slerb (cells)", data=sdata)

    # Budget prediction against the measurement
    pred = budget["prediction"]
    bfun = "src.analysis.error_budget.ssb_budget.build_ssb_budget (prediction)"
    bdata = "SSB budget rows at the SSB operating point (see the SSB budget table entries)"
    v, lo, hi = stage_bounds(pred["detected"])
    add("ssb_budget_detected_total_intro", "Introduction", "Error budget prediction of the SSB conditional error "
        "per gate", v, low=lo, high=hi, display="e-5", function=bfun, data=bdata)
    for key, sec in (("ssb_budget_detected_total_methods", "Methods: Randomized benchmarking"),
                     ("ssb_budget_detected_total_budget", "Methods: Error budget")):
        add(key, sec, "Error budget prediction of the SSB conditional error per gate", v, low=lo, high=hi,
            display="e-4", function=bfun, data=bdata)
    vr, lor, hir = stage_bounds(pred["raw"])
    add("ssb_budget_raw_total", "Methods: Error budget", "Error budget prediction of the SSB raw error per gate",
        vr, low=lor, high=hir, display="%", function=bfun, data=bdata)
    sp = ((hi - lo) / 2)
    sigma = abs(v - r) / math.hypot(sp, sr)
    add("ssb_budget_vs_measured_sigma", "Methods: Error budget", "Separation of predicted and measured conditional "
        "error, |pred − meas| / sqrt(σ_pred² + σ_meas²) (σ_pred: mean of the two sides)", sigma, units="σ",
        display="σ", sig=1, function=f"{bfun}; {qf}", data=f"{bdata}; {pool}")

    # RF single-qubit-control contribution to the detected SSB budget
    rows = {row["key"]: row for row in budget["components"]}
    rf_keys = ("line_field", "line_harmonics", "ion_splitting", "rf_over_rotation", "rf_offset")
    rf_sum = sum(rows[k]["detected"]["value"] for k in rf_keys)
    add("ssb_budget_rf_detected", "Methods: Randomized benchmarking", "Detected error per gate from RF pulse "
        "amplitude and frequency imperfections (sum of the 60 Hz, 120/180 Hz, ion-splitting, RF over-rotation and "
        "RF common-detuning rows)", rf_sum, display="sci", sig=1, function=bfun + " (rows " + ", ".join(rf_keys) + ")",
        data=bdata)
    add("ssb_budget_rf_detected_share", "Methods: Randomized benchmarking", "Share of the predicted detected total "
        "from those RF rows", rf_sum / v, units="1", display="", sig=2, function=bfun, data=bdata)

    h = haar_to_ssb_ratio()
    add("haar_to_ssb_ratio", "Methods: Randomized benchmarking", "Modelled ratio (1 − F_Haar) / (1 − F_SSB) for the "
        "budget's mix of detected errors", h["factor"], units="1", display="", sig=2,
        function="src.analysis.error_budget.haar_ratio.haar_to_ssb_ratio (factor)", data="SSB budget detected rows; channel "
        "simulations of the SSB sequence")


def ssb_table(budget):
    """Every row and total of the SSB budget table (results/ssb_error_budget_table.tex), units 1e-4 per gate."""
    sec = "Supplementary: SSB error budget table"
    fun = "src.analysis.error_budget.ssb_budget.build_ssb_budget"
    for row in budget["components"]:
        for stage in ("raw", "detected"):
            st = row[stage]
            if st is None:
                continue
            v, lo, hi = stage_bounds(st)
            add(f"ssb_table_{row['key']}_{stage}", sec,
                f"SSB budget row '{row['label'].replace(chr(10), ' ')}', {'uncorrected' if stage == 'raw' else 'error detection'}, per inserted gate",
                v, low=lo, high=hi, display="e-4" if v >= 1e-7 or v == 0 else "sci",
                function=f"{fun} (row {row['key']}, {stage})", data=row["source"])
    for name in ("prediction", "benchmark"):
        for stage in ("raw", "detected"):
            v, lo, hi = stage_bounds(budget[name][stage])
            add(f"ssb_table_{name}_{stage}", sec, f"SSB budget table: {'predicted total' if name == 'prediction' else 'measured SSB error per gate'}, "
                f"{'uncorrected' if stage == 'raw' else 'error detection'}", v, low=lo, high=hi, display="e-4",
                function=f"{fun} ({name}, {stage})", data="SSB budget rows; SSB pool of 69 blocks")


def ssb_calibrations(budget):
    """Calibration values quoted in the Methods error budget, from the functions the budget rows use."""
    from src.analysis.error_channels import ssb_motion as motion
    from src.analysis.calibrations.detection_miss import single_ion_miss
    from src.analysis.calibrations.d52_lifetime import d52_lifetime
    from src.analysis.calibrations.raman_intensity_noise import raman_rabi_split
    from src.analysis.calibrations.raman_scattering_sublevels import analyze_nov18_scattering
    from src.analysis.error_budget.spin_flip_rows import ssb_error_shares, ssb_timing
    from src.analysis.calibrations.spin_flip_rate import spin_flip_fit
    from src.analysis.error_budget.ssb_program_rows import BRANCHING, replay_timing
    from src.analysis.error_budget.ssb_raman_rows import operating_point, raman_gate_error, spin_echo_rate
    from src.analysis.calibrations.two_ion_displacement import freq_to_distance
    from src.analysis.calibrations.zeeman_splitting import ion_splitting_hz

    sec = "Methods: Error budget"
    rows = {row["key"]: row for row in budget["components"]}
    bfun = "src.analysis.error_budget.ssb_budget.build_ssb_budget"

    def row_entry(key, row, stage, desc, display, **kw):
        v, lo, hi = stage_bounds(rows[row][stage])
        add(key, kw.pop("section", sec), desc, v, low=lo, high=hi, display=display,
            function=f"{bfun} (row {row}, {stage})", data=rows[row]["source"], **kw)

    # Raman intensity noise and unequal illumination
    split = raman_rabi_split("supplement.ssb_error_budget_table")
    rdata = "one-ion RamanRabiND scans RIDs 146191-146212, two-ion scans RIDs 146168-146183 (18-19 Nov 2026)"
    rfun = "src.analysis.calibrations.raman_intensity_noise.raman_rabi_split"
    for i, b in enumerate(("Raman0", "Raman1")):
        g = split[b]["one_ion"]["gaussian"]
        t = split[b]["two_ion"]["delta_with_one_ion_sigma"]
        add(f"raman_pulse_area_noise_beam{i + 1}", sec, f"Single-beam shot-to-shot fractional pulse-area (Rabi-rate) "
            f"spread, beam {i + 1}, one ion", g["sigma"], err=g["sigma_err"], display="%",
            function=f"{rfun} ({b} one_ion gaussian)", data=rdata)
        add(f"raman_illumination_half_difference_beam{i + 1}", sec, f"Fractional half-difference of the two ions' "
            f"intensities, beam {i + 1}", t["delta"], err=t["delta_err_total"], display="%",
            function=f"{rfun} ({b} two_ion delta_with_one_ion_sigma)", data=rdata)
    row_entry("raman_intensity_raw", "raman_intensity", "raw", "Raman intensity noise, raw SSB error per gate", "%")
    row_entry("raman_intensity_detected", "raman_intensity", "detected", "Raman intensity noise, detected SSB error "
              "per gate", "sci")
    row_entry("raman_illumination_raw", "raman_illumination", "raw", "Unequal illumination, raw SSB error per gate "
              "(mean of the two sign cases; interval spans them)", "%")
    row_entry("raman_illumination_detected", "raman_illumination", "detected", "Unequal illumination, detected SSB "
              "error per gate", "sci")
    op = operating_point()
    d = [split[b]["two_ion"]["delta_with_one_ion_sigma"]["delta"] for b in ("Raman0", "Raman1")]
    same = raman_gate_error(op["mean_beam_areas_rad"], delta=(d[0], d[1]))
    opposite = raman_gate_error(op["mean_beam_areas_rad"], delta=(d[0], -d[1]))
    gfun = "src.analysis.error_budget.ssb_raman_rows.raman_gate_error at the measured half-differences"
    add("raman_illumination_raw_same", sec, "Unequal illumination raw error if the same ion is brighter in both "
        "beams", same["raw"], display="%", sig=2, function=gfun, data=rdata)
    add("raman_illumination_raw_opposite", sec, "Unequal illumination raw error if opposite ions are brighter",
        opposite["raw"], display="%", sig=1, function=gfun, data=rdata)

    # Scattering
    sc = analyze_nov18_scattering("methods.fig_error_budget_calibrations")
    sfun = "src.analysis.calibrations.raman_scattering_sublevels.analyze_nov18_scattering (gamma_scat, ± m inverse-variance mean)"
    for m in (0.5, 1.5, 2.5):
        st = [s for s in sc.states.values() if abs(abs(s.m_j) - m) < 1e-9]
        w = np.array([s.gamma_scat_err for s in st]) ** -2.0
        val = float(w @ np.array([s.gamma_scat for s in st]) / w.sum())
        add(f"raman_scattering_rate_m{int(2 * m)}_2", sec, f"Raman scattering rate out of D5/2 for |m| = "
            f"{int(2 * m)}/2 (mean of m = ±{int(2 * m)}/2)", val, err=float(w.sum() ** -0.5), units="s⁻¹",
            display="s⁻¹", function=sfun, data="18 Nov 2026 scattering scans RIDs 145871-145976")
    row_entry("scattering_loss_probability", "scattering_loss", "raw", "Scattering probability out of D5/2 per "
              "gate (all detected)", "e-3")
    add("scattering_return_fraction", sec, "Fraction of scattering events returning to D5/2 (P3/2 → D5/2 "
        "branching)", BRANCHING, display="%", sig=1, function="src.analysis.error_budget.ssb_program_rows.BRANCHING",
        data="published branching ratio")
    row_entry("scattering_returns_raw", "d52_returns", "raw", "Scattering returns to D5/2, raw error per gate", "e-5")
    row_entry("scattering_returns_detected", "d52_returns", "detected", "Scattering returns to D5/2, detected error "
              "per gate", "e-5")

    # Spin dephasing
    echo = spin_echo_rate("supplement.ssb_error_budget_table")
    efun = "src.analysis.error_budget.ssb_raman_rows.spin_echo_rate"
    edata = "spin-echo calibrations RID 123873 (4 Nov 2026) and RID 145979 (18 Nov 2026)"
    g, dg = echo["gamma_s_inv"], echo["gamma_err_s_inv"]
    add("spin_echo_dephasing_rate", sec, "Spin-echo white-noise dephasing rate γ (inverse-variance mean)", g,
        err=dg, units="s⁻¹", display="s⁻¹", function=efun, data=edata)
    add("spin_echo_t2", sec, "Spin-echo coherence time between neighbouring states T2E = 1/γ", 1 / g, err=dg / g ** 2,
        units="s", display="s", function=efun, data=edata)
    timing = ssb_timing()
    tfun = "src.analysis.error_budget.spin_flip_rows.ssb_timing (exposure-weighted gate_duration_s of the blocks)"
    tdata = "settings of the 69 SSB blocks"
    add("ssb_time_in_jx_eigenstate", sec, "Time per inserted gate during which the ions are in the Jx eigenstate "
        "(mean inserted-gate duration)", timing["gate"] * 1e6, units="µs", display="µs", sig=3, function=tfun,
        data=tdata)
    row_entry("spin_dephasing_raw", "spin_dephasing", "raw", "Spin dephasing, raw error per gate", "e-4")
    row_entry("spin_dephasing_detected", "spin_dephasing", "detected", "Spin dephasing, detected error per gate",
              "sci")

    # RF and line-field rows
    row_entry("rf_common_detuning_raw", "rf_offset", "raw", "RF common detuning, raw error per gate", "e-6")
    row_entry("rf_common_detuning_detected", "rf_offset", "detected", "RF common detuning, conditional error per gate",
              "e-6")
    row_entry("line_field_60hz_detected", "line_field", "detected", "Residual 60 Hz line field, conditional error "
              "per gate", "e-5")
    row_entry("line_field_harmonics_detected", "line_harmonics", "detected", "Residual 120 and 180 Hz line field, "
              "conditional error per gate", "e-5")
    g_par = motion.gate_parameters()
    mfun = "src.analysis.error_channels.ssb_motion.gate_parameters (exposure-weighted COM frequency of the blocks)"
    add("ion_separation_ssb", sec, "Ion separation at the operating COM frequency (equilibrium two-ion distance)",
        freq_to_distance(g_par["mode_frequency_hz"]) * 1e6, units="µm", display="µm", sig=2,
        function=f"src.analysis.calibrations.two_ion_displacement.freq_to_distance; {mfun}", data=tdata)
    z = ion_splitting_hz()
    zdata = "S1/2 Ramsey phase scans RIDs 138772/138773 (15 Nov 2026), scaled to D5/2"
    add("ion_splitting_per_ion_detuning", sec, "Each ion's D5/2 detuning from the midpoint (half the ion-ion "
        "splitting)", z["value"] / 2, err=z["error"] / 2, units="Hz", display="Hz",
        function="src.analysis.calibrations.zeeman_splitting.ion_splitting_hz (value / 2)", data=zdata)
    add("rf_pi_time_ssb", sec, "RF π time of the SSB blocks (exposure-weighted)", replay_timing()["pi_time_s"] * 1e6,
        units="µs", display="µs", sig=3, function="src.analysis.error_budget.ssb_program_rows.replay_timing (pi_time_s)",
        data=tdata)
    row_entry("ion_splitting_raw", "ion_splitting", "raw", "Ion-ion Zeeman splitting, raw error per gate", "e-6")
    row_entry("ion_splitting_detected", "ion_splitting", "detected", "Ion-ion Zeeman splitting, conditional error "
              "per gate", "e-6")
    row_entry("rf_over_rotation_raw", "rf_over_rotation", "raw", "RF pulse-area error, raw error per gate", "e-5")
    row_entry("rf_over_rotation_detected", "rf_over_rotation", "detected", "RF pulse-area error, conditional error "
              "per gate", "e-8")

    # Spin flips
    flip = spin_flip_fit()
    ffun = "src.analysis.calibrations.spin_flip_rate.spin_flip_fit (gamma, gamma_total_error)"
    fdata = "SpinFlipT1 runs RIDs 142420-145583 (17-18 Nov 2026)"
    add("spin_flip_rate", sec, "Spin-flip rate from |+1/2> per ion", flip["gamma"], err=flip["gamma_total_error"],
        units="s⁻¹", display="s⁻¹", function=ffun, data=fdata,
        context="also Supplementary: Bell-state error budget (spin flips)")
    row_entry("spin_flip_raw", "transverse_field", "raw", "Spin flips, raw error per gate", "e-6")
    row_entry("spin_flip_detected", "transverse_field", "detected", "Spin flips, conditional error per gate", "e-6")
    shares = ssb_error_shares(timing)
    add("spin_flip_undetected_share", sec, "Share of spin flips that give undetected errors (common-field gate-"
        "channel model; independent noise per ion gives the other value in the note)",
        shares["common"]["error_detected"], display="%", sig=2,
        function="src.analysis.error_budget.spin_flip_rows.ssb_error_shares (common, error_detected)", data=tdata, note=f"independent noise per ion: {100 * shares['independent']['error_detected']:.1f}%")

    # Motion
    th = motion.sideband_thermometry(motion.THERMOMETRY_RIDS["com"])
    add("com_occupation_ssb", sec, "COM mean occupation (SSB data set)", th["nbar"], err=th["error"], display="",
        function="src.analysis.error_channels.ssb_motion.sideband_thermometry", data=f"SidebandThermometry RID {th['rid']}")
    row_entry("motion_thermal_raw", "motion_thermal", "raw", "COM thermal occupation and beyond-Lamb-Dicke, raw "
              "error per gate", "e-4")
    row_entry("motion_thermal_detected", "motion_thermal", "detected", "COM thermal occupation and beyond-Lamb-Dicke, "
              "detected error per gate", "e-9")
    heat = motion.com_heating()
    add("com_heating_rate", sec, "COM heating rate (two ions)", heat["rate"], err=heat["rate_error"],
        units="quanta/s", display="quanta/s", function="src.analysis.error_channels.ssb_motion.com_heating",
        data=f"SidebandThermometry RIDs {heat['base']['rid']}/{heat['delayed']['rid']}")
    row_entry("motion_heating_raw", "motion_heating", "raw", "COM heating, raw error per gate", "e-3")
    row_entry("motion_heating_detected", "motion_heating", "detected", "COM heating, detected error per gate", "sci")
    drift = motion.mode_drift_channel()["precision"]
    add("mode_frequency_spread", sec, "RMS spread of the COM mode frequency (matched calibration scans)",
        drift["sigma_hz"], err=drift["sigma_error_hz"], units="Hz", display="Hz",
        function="src.analysis.error_channels.ssb_motion.mode_drift_channel (precision)",
        data=f"MotionalCatContrastVsPulseTime scans RIDs {motion.MODE_SCAN_RIDS[0]}-{motion.MODE_SCAN_RIDS[1]}")
    row_entry("mode_drift_raw", "motion_mode_drift", "raw", "Mode-frequency variation, raw error per gate", "e-4")
    row_entry("mode_drift_detected", "motion_mode_drift", "detected", "Mode-frequency variation, conditional error "
              "per gate", "sci")
    row_entry("vibration_raw", "motion_vibration", "raw", "Beam-path vibration, raw error per gate", "e-3")
    row_entry("vibration_detected", "motion_vibration", "detected", "Beam-path vibration, detected error per gate",
              "sci")
    st = motion.sideband_thermometry(motion.THERMOMETRY_RIDS["stretch"])
    add("stretch_occupation_ssb", sec, "Stretch-mode mean occupation (SSB data set)", st["nbar"], err=st["error"],
        display="", function="src.analysis.error_channels.ssb_motion.sideband_thermometry",
        data=f"SidebandThermometry RID {st['rid']}")
    row_entry("spectator_raw", "spectator_modes", "raw", "Spectator Debye-Waller, raw error per gate", "e-6")
    row_entry("spectator_detected", "spectator_modes", "detected", "Spectator Debye-Waller, detected error per gate",
              "sci")

    # D5/2 decay and missed flags
    life = d52_lifetime("supplement.ssb_error_budget_table")
    add("d52_lifetime", sec, "D5/2 lifetime", life.tau, err=life.tau_err, units="s", display="s",
        function="src.analysis.calibrations.d52_lifetime.d52_lifetime", data="QuenchTest RID 106701")
    add("d52_dwell_per_gate", sec, "Additional D5/2 dwell time per inserted gate (mean inserted-gate duration)",
        timing["gate"] * 1e6, units="µs", display="µs", sig=4, function=tfun, data=tdata)
    row_entry("d52_decay_raw", "d52_decay", "raw", "D5/2 decay, raw error per gate", "e-4")
    miss = single_ion_miss()
    add("detection_miss_probability", sec, "Probability of missing a bright ion in fluorescence detection",
        miss["p1"], err=miss["p1_err"], display="e-4", function="src.analysis.calibrations.detection_miss.single_ion_miss",
        data="detection histograms RIDs 145985, 145988, 145991, 145994 (18 Nov 2026)")
    row_entry("missed_flags_detected", "missed_flags", "detected", "Missed erasure flags, conditional error per gate",
              "e-10")

    # Gate timing and constants quoted in the Methods gate description
    sec_rb = "Methods: Randomized benchmarking"
    add("ssb_loop_time", "Methods: Entangling gate", "Loop duration t_loop of the SSB gate (exposure-weighted)",
        timing["loop"] * 1e6, units="µs", display="µs", sig=3,
        function="src.analysis.error_budget.spin_flip_rows.ssb_timing (loop)", data=tdata,
        context="also Methods: Randomized benchmarking ('t_loop ≈ 115 µs')")
    add("ssb_time_per_inserted_gate", sec_rb, "Total time per added entangling gate (mean inserted-gate duration)",
        timing["gate"] * 1e6, units="µs", display="µs", sig=4, function=tfun, data=tdata)
    add("ssb_rf_echo_pulse", sec_rb, "RF π echo pulse between the loops (exposure-weighted RF π time)",
        replay_timing()["pi_time_s"] * 1e6, units="µs", display="µs", sig=2,
        function="src.analysis.error_budget.ssb_program_rows.replay_timing (pi_time_s)", data=tdata)
    add("eta_com_two_ion", "Methods: Entangling gate", "Two-ion COM Lamb-Dicke parameter at the operating COM "
        "frequency", g_par["eta"], display="", sig=2, function="src.analysis.error_channels.ssb_motion.gate_parameters (eta)",
        data=tdata)
    add("eta_single_ion", "Methods: Entangling gate", "Single-ion Lamb-Dicke parameter in the same trap",
        motion.ld_param(2 * np.pi * g_par["mode_frequency_hz"], n_ions=1), display="", sig=2,
        function="src.analysis.error_channels.ssb_motion.ld_param (n_ions=1)", data=tdata)



# ----------------------------------------------------------------------------------------------------------------
# Bell state: measurement, budget and the Fig. 2 experiments


BELL_ROWS = {  # budget key -> manuscript row label
    "quadrupole_spam": "729 nm preparation and readout",
    "raman_beam_noise": "Raman Jz² pulse-area noise",
    "spin_dephasing": "Spin dephasing",
    "d52_decay": "D5/2 decay during gate",
    "spin_flips": "Transverse magnetic-field noise (spin flips)",
    "heating": "COM motional heating",
    "spectator_modes": "Axial spectator Debye-Waller noise",
    "oold": "Beyond-Lamb-Dicke effects",
    "scattering_loss": "Raman scattering out of D5/2",
    "d52_returns": "Scattering returns to D5/2",
    "unequal_illumination": "Unequal beam illumination",
    "displacement": "Displacement noise (beam-path vibration)",
    "mode_drift": "Mode-frequency drift",
    "rf_control": "RF-detuning preparation/readout error",
}
BELL_DATA = {
    "quadrupole_spam": "two-ion 729 nm SPAM calibration RID 112428",
    "raman_beam_noise": "single-ion Jz² Rabi decays RIDs 107226/107228",
    "spin_dephasing": "spin echo RID 123873",
    "d52_decay": "D5/2 lifetime RID 106701",
    "spin_flips": "SpinFlipT1 runs RIDs 142420-145583",
    "heating": "COM heating RID 108996",
    "spectator_modes": "stretch thermometry RID 106522",
    "oold": "waveform of RID 107669 at the mean loop time",
    "scattering_loss": "bright-loss rates RIDs 108363, 108366-108370",
    "d52_returns": "bright-loss rates RIDs 108363, 108366-108370",
    "unequal_illumination": "two-ion and single-ion Jz² Rabi decays RIDs 107333/107334, 107226/107228",
    "displacement": "interferometer displacement records (data/inputs/beam_path_displacement)",
    "mode_drift": "trap-frequency scans RIDs 66604-66646",
    "rf_control": "two-ion Ramsey splitting RID 109002",
}
STAGES = ("raw", "error_corrected", "error_detected")
STAGE_NAMES = dict(raw="uncorrected", error_corrected="ideal correction", error_detected="error detection")


def bell_numbers():
    from src.analysis.error_budget.bell_budget import bell_state_budget, mean_loop_time_s, measured_bell_benchmark
    from src.analysis.error_channels.spectator_modes import analyze_logical_gate_spectators
    from src.analysis.calibrations.raman_beam_noise import fit_raman_area_noise
    from src.analysis.error_budget.spin_flip_rows import BELL_STORAGE_S, spin_flip_errors
    from src.analysis.calibrations.spin_flip_rate import spin_flip_fit

    bfun = "src.analysis.error_budget.bell_budget.bell_state_budget"
    budget = bell_state_budget()
    comps = {c["key"]: c for c in budget["components"]}
    fit = spin_flip_fit()
    flips = spin_flip_errors(fit["gamma"], fit["gamma_total_error"], BELL_STORAGE_S, "bell")
    tsec = "Supplementary: Bell-state error budget table"
    totals = {s: [0.0, 0.0, 0.0] for s in STAGES}  # value, lower side, upper side (added linearly, as the table)
    bounds = {}
    for key, label in BELL_ROWS.items():
        for s in STAGES:
            if key == "spin_flips":
                v, lo, hi = flips[s]
                fun = "src.analysis.error_budget.spin_flip_rows.spin_flip_errors (Bell storage time; spin_flip_rate.spin_flip_fit)"
            else:
                v, lo, hi = scenario_bounds(comps[key]["scenarios"][s])
                fun = f"{bfun} (component {key}, {s})"
            bounds[(key, s)] = (v, lo, hi)
            totals[s][0] += v
            if lo is not None:
                totals[s][1] += v - lo
                totals[s][2] += hi - v
            add(f"bell_table_{key}_{s}", tsec, f"Bell budget row '{label}', {STAGE_NAMES[s]}", v, low=lo, high=hi,
                display="e-4" if v >= 1e-7 or v == 0 else "sci", function=fun, data=BELL_DATA[key])
    tfun = "scripts/make_bell_budget_table.py totals: rows of bell_state_budget plus the spin-flip row, linear errors"
    tdata = "Bell budget rows at the mean loop time of the raw and detected acquisitions"
    for s in STAGES:
        v, lo, hi = totals[s]
        add(f"bell_table_prediction_{s}", tsec, f"Bell budget predicted total, {STAGE_NAMES[s]}", v, low=v - lo,
            high=v + hi, display="e-4", function=tfun, data=tdata)
    meas = measured_bell_benchmark()["scenarios"]
    mfun = "src.analysis.error_budget.bell_budget.measured_bell_benchmark"
    raw_data = "raw: populations RID 107615, parity scan RID 107616"
    det_data = "detected: populations RID 112971, parity scans RIDs 112965/112968 (parametric bootstrap, 1000)"
    for s, data in (("raw", raw_data), ("error_detected", det_data)):
        v, lo, hi = scenario_bounds(meas[s])
        add(f"bell_table_measured_{s}", tsec, f"Measured Bell-state error, {STAGE_NAMES[s]}", v, low=lo, high=hi,
            display="e-4", function=mfun, data=data)

    # Main text and Supplementary text
    sec = "Logical Bell states"
    fr, frlo, frhi = scenario_bounds(meas["raw"])
    fd, fdlo, fdhi = scenario_bounds(meas["error_detected"])
    add("bell_raw_fidelity", sec, "Raw logical Bell-state fidelity", 1 - fr, low=1 - frhi, high=1 - frlo,
        display="%", function=mfun, data=raw_data,
        context="also Methods: Entangling gate; Supplementary: Bell-state error budget")
    add("bell_detected_fidelity", sec, "Error-detected logical Bell-state fidelity", 1 - fd, low=1 - fdhi,
        high=1 - fdlo, display="%", function=mfun, data=det_data,
        context="also Methods: Entangling gate; Supplementary: Bell-state error budget")
    add("bell_detected_infidelity_methods", "Methods: Randomized benchmarking", "Error-detected Bell-state "
        "infidelity", fd, display="%", sig=1, function=mfun, data=det_data)
    pv, plo, phi = totals["raw"]
    add("bell_predicted_raw_fidelity", sec, "Predicted raw Bell-state fidelity (1 − budget total)", 1 - pv,
        low=1 - pv - phi, high=1 - pv + plo, display="%", function=tfun, data=tdata,
        context="also Supplementary: Bell-state error budget")
    add("bell_predicted_raw_error", sec, "Predicted raw Bell-state error (budget total)", pv, low=pv - plo,
        high=pv + phi, display="%", function=tfun, data=tdata)
    dv, dlo, dhi = totals["error_detected"]
    add("bell_predicted_detected_fidelity", sec, "Predicted error-detected Bell-state fidelity", 1 - dv,
        low=1 - dv - dhi, high=1 - dv + dlo, display="%", function=tfun, data=tdata,
        context="also Supplementary: Bell-state error budget")
    v, lo, hi = bounds[("raman_beam_noise", "raw")]
    add("bell_raman_pulse_area_pp", sec, "Raman pulse-area noise share of the predicted raw error", v, low=lo,
        high=hi, display="pp", function=f"{bfun} (raman_beam_noise, raw)", data=BELL_DATA["raman_beam_noise"])
    v, lo, hi = bounds[("unequal_illumination", "raw")]
    add("bell_unequal_illumination_pp", sec, "Unequal illumination share of the predicted raw error", v,
        display="pp", sig=2, function=f"{bfun} (unequal_illumination, raw)", data=BELL_DATA["unequal_illumination"])
    v, lo, hi = bounds[("quadrupole_spam", "error_detected")]
    add("bell_spam_detected", sec, "SPAM (readout) error on accepted trials", v, low=lo, high=hi, display="%",
        function=f"{bfun} (quadrupole_spam, error_detected)", data=BELL_DATA["quadrupole_spam"],
        context="also Supplementary: Bell-state error budget (729 nm readout)")

    ssec = "Supplementary: Bell-state error budget"
    spam = comps["quadrupole_spam"]
    p = spam["rejection_probability"]
    n = 8000
    add("bell_preparation_failure", ssec, "729 nm preparation failure probability (two-ion SPAM calibration; "
        "binomial error)", p, err=math.sqrt(p * (1 - p) / n), display="%",
        function="src.analysis.error_channels.readout_spam.analyze_logical_gate_spam (preparation_rejection)",
        data=BELL_DATA["quadrupole_spam"])
    v, lo, hi = bounds[("quadrupole_spam", "raw")]
    add("bell_spam_raw", ssec, "729 nm SPAM contribution to the raw and recovered errors", v, low=lo, high=hi,
        display="%", function=f"{bfun} (quadrupole_spam, raw)", data=BELL_DATA["quadrupole_spam"])
    rf = comps["rf_control"]
    add("bell_rf_difference_frequency", ssec, "Ion-ion RF difference frequency (Bell experiments)", rf["delta_f_hz"],
        err=rf["delta_f_err_hz"], units="Hz", display="Hz", function=f"{bfun} (rf_control delta_f_hz)",
        data=BELL_DATA["rf_control"])
    add("bell_rf_per_ion_detuning", ssec, "Per-ion RF detuning (half the difference frequency)",
        rf["delta_f_hz"] / 2, err=rf["delta_f_err_hz"] / 2, units="Hz", display="Hz",
        function=f"{bfun} (rf_control delta_f_hz / 2)", data=BELL_DATA["rf_control"])
    add("bell_rf_pi_time", ssec, "RF π pulse duration (Bell timeline)", budget["timing"]["rf_pi_calibration_s"] * 1e6,
        units="µs", display="µs", sig=4, function=f"{bfun} (timing rf_pi_calibration_s)",
        data="gate-era datasets of RID 107669")
    for s in STAGES:
        v, lo, hi = bounds[("rf_control", s)]
        add(f"bell_rf_spam_{s}", ssec, f"RF-detuning SPAM Bell error, {STAGE_NAMES[s]}", v, low=lo, high=hi,
            display="e-4" if s != "error_detected" else "sci", function=f"{bfun} (rf_control, {s})",
            data=BELL_DATA["rf_control"])
    beams = fit_raman_area_noise(figure_id=BELL_TABLE)["beams"]
    for i, b in enumerate(beams):
        add(f"bell_intensity_noise_beam{i + 1}", ssec, f"Single-ion fractional intensity (pulse-area) fluctuation, "
            f"beam {i + 1} (Bell experiments)", b["fractional_area_std"], err=b["fractional_area_std_err"],
            display="%", function="src.analysis.calibrations.raman_beam_noise.fit_raman_area_noise",
            data=BELL_DATA["raman_beam_noise"])
    ill = comps["unequal_illumination"]
    for i in range(2):
        add(f"bell_illumination_half_difference_beam{i + 1}", ssec, f"Fractional half-difference of the two ions' "
            f"intensities, beam {i + 1} (Bell experiments)", ill["half_differences"][i],
            err=ill["half_difference_errors"][i], display="%",
            function=f"{bfun} (unequal_illumination half_differences)", data=BELL_DATA["unequal_illumination"])
    v, lo, hi = bounds[("unequal_illumination", "raw")]
    add("bell_unequal_illumination_raw", ssec, "Unequal illumination raw Bell error", v, low=lo, high=hi,
        display="%", function=f"{bfun} (unequal_illumination, raw)", data=BELL_DATA["unequal_illumination"])
    v, lo, hi = bounds[("unequal_illumination", "error_corrected")]
    add("bell_unequal_illumination_corrected", ssec, "Unequal illumination Bell error after ideal correction", v,
        low=lo, high=hi, display="sci", function=f"{bfun} (unequal_illumination, error_corrected)",
        data=BELL_DATA["unequal_illumination"])
    for s in STAGES:
        v, _, _ = bounds[("oold", s)]
        add(f"bell_beyond_ld_{s}", ssec, f"Beyond-Lamb-Dicke Bell infidelity, {STAGE_NAMES[s]}", v, display="sci",
            sig=3 if s == "error_corrected" else 2, function=f"{bfun} (oold, {s})", data=BELL_DATA["oold"])
    spec = analyze_logical_gate_spectators(figure_id=BELL_TABLE)
    sfun = "src.analysis.error_channels.spectator_modes.analyze_logical_gate_spectators"
    case = spec["cases"][spec["primary_case"]]
    add("bell_stretch_occupation", ssec, "Stretch-mode occupation (Bell experiments)", case["nbar"],
        err=case["nbar_uncertainty"], display="", function=f"{sfun} (primary case nbar)",
        data=f"stretch thermometry RID {case['thermometry_rid']}",
        context="also Methods: Local recovery")
    add("bell_stretch_eta", ssec, "Stretch-mode Lamb-Dicke parameter", math.sqrt(case["eta_squared"]), display="",
        sig=2, function=f"{sfun} (sqrt eta_squared)", data="trap geometry")
    v, lo, hi = bounds[("spectator_modes", "raw")]
    add("bell_spectator_raw", ssec, "Spectator Debye-Waller raw Bell error", v, low=lo, high=hi, display="e-5",
        function=f"{bfun} (spectator_modes, raw)", data=BELL_DATA["spectator_modes"])
    for s in ("error_corrected", "error_detected"):
        v, lo, hi = bounds[("spectator_modes", s)]
        add(f"bell_spectator_{s}", ssec, f"Spectator Debye-Waller Bell error, {STAGE_NAMES[s]}", v, low=lo, high=hi,
            display="sci", function=f"{bfun} (spectator_modes, {s})", data=BELL_DATA["spectator_modes"])
    com = spec["thermometry"]["com"]
    add("bell_com_occupation", "Methods: Local recovery", "COM occupation during the two-ion recovery experiments",
        com["nbar"], err=com["nbar_uncertainty"], display="", function=f"{sfun} (thermometry com)",
        data=f"COM thermometry RID {com['rid']}")
    v, lo, hi = flips["error_detected"]
    add("bell_spin_flip_detected", ssec, "Spin-flip Bell error after ideal detection", v, low=lo, high=hi,
        display="e-6", function="src.analysis.error_budget.spin_flip_rows.spin_flip_errors (Bell, error_detected)",
        data=BELL_DATA["spin_flips"])
    scat = budget["scattering"]
    loss, loss_lo, loss_hi = bounds[("scattering_loss", "raw")]
    det = scat["branching"]["detected"]
    add("bell_total_scattering_probability", ssec, "Total Raman scattering probability per Bell gate (loss out of "
        "D5/2 divided by the detected branching fraction)", loss / det, err=(loss - loss_lo) / det, display="e-3",
        function=f"{bfun} (scattering_loss; scattering branching)", data=BELL_DATA["scattering_loss"])
    dep = comps["spin_dephasing"]
    add("bell_dephasing_rate", ssec, "Spin-echo decoherence rate at the time of the Bell measurements",
        dep["gamma_s_inv"], err=dep["gamma_err_s_inv"], units="s⁻¹", display="s⁻¹",
        function=f"{bfun} (spin_dephasing gamma_s_inv)", data=BELL_DATA["spin_dephasing"])
    v, lo, hi = bounds[("spin_dephasing", "raw")]
    add("bell_dephasing_raw", ssec, "Spin dephasing raw Bell error", v, low=lo, high=hi, display="e-4",
        function=f"{bfun} (spin_dephasing, raw)", data=BELL_DATA["spin_dephasing"])
    for s in ("error_corrected", "error_detected"):
        v, lo, hi = bounds[("spin_dephasing", s)]
        add(f"bell_dephasing_{s}", ssec, f"Spin dephasing Bell error, {STAGE_NAMES[s]}", v, low=lo, high=hi,
            display="sci", function=f"{bfun} (spin_dephasing, {s})", data=BELL_DATA["spin_dephasing"])
    add("bell_loop_time", "Methods: Entangling gate", "Loop duration in the Bell-state measurements (mean of the raw "
        "and detected acquisitions)", mean_loop_time_s() * 1e6, units="µs", display="µs", sig=2,
        function="src.analysis.error_budget.bell_budget.mean_loop_time_s", data="RIDs 107616, 112965/112968",
        context="also Methods: Randomized benchmarking")
    return budget


def fig2_numbers():
    """Bell acceptance, injected-noise experiments and break-even points, with the calls of Fig. 2."""
    from figures.panels.kick_sweep_axis import KICK_MAX_US
    from src.analysis.error_injection.kick_model import analyze_kick_model
    from src.analysis.error_injection.kick_sweep import SCAN_RIDS, analyze_kick_sweep
    from src.analysis.benchmarking.bell_state_fidelity import fit_direct_logical_gate_fidelity
    from src.analysis.error_injection.power_model import analyze_power_model
    from src.analysis.error_injection.power_sweep import analyze_power_sweep
    from figures.panels.power_sweep_panel import X_MAX_PERCENT
    from src.data.loader import load_experiment

    ed = fit_direct_logical_gate_fidelity(load_experiment(112971, figure_id=FIG2),
                                          [load_experiment(rid, figure_id=FIG2) for rid in (112965, 112968)],
                                          n_boot=1000, seed=42)
    acc = 1 - ed.erasure_at_parity_time
    add("bell_detected_acceptance", "Logical Bell states", "Fraction of error-detected Bell trials accepted (1 − "
        "fitted erasure fraction at the gate time)", acc, err=ed.erasure_at_parity_time_err, display="%",
        function="src.analysis.benchmarking.bell_state_fidelity.fit_direct_logical_gate_fidelity (erasure_at_parity_time)",
        data="populations RID 112971, parity scans RIDs 112965/112968")

    sec = "Correcting entangling-gate errors"
    power = analyze_power_sweep(figure_id=FIG2, n_boot=1000)
    pfun = "src.analysis.error_injection.power_sweep.analyze_power_sweep"
    pdata = "injected Raman power sweep runs of src.analysis.error_injection.power_sweep.DATA_RIDS"
    i = int(np.argmax(power.delta))
    for name in ("raw", "corrected"):
        f, m, pl = power.fidelity[name][i], power.fidelity_err_minus[name][i], power.fidelity_err_plus[name][i]
        add(f"power_fidelity_{name}_max", sec, f"Bell fidelity at the largest power offset, {name}", f, low=f - m,
            high=f + pl, display="%", function=f"{pfun} (fidelity {name})", data=pdata)
    fmin = float(np.min(power.fidelity["detected"]))
    add("power_detected_fidelity_min", sec, "Lowest error-detected Bell fidelity over the power range", fmin,
        display="%", sig=3, function=f"{pfun} (fidelity detected)", data=pdata)
    zero = int(np.argmin(power.delta))
    add("power_rejected_no_noise", sec, "Rejected fraction with no added power noise", power.detected_erasure[zero],
        display="%", sig=2, function=f"{pfun} (detected_erasure)", data=pdata)
    add("power_rejected_max", sec, "Largest rejected fraction over the power range",
        float(np.max(power.detected_erasure)), display="%", sig=2, function=f"{pfun} (detected_erasure)", data=pdata)
    pmodel = analyze_power_model(np.linspace(0, X_MAX_PERCENT / 100, 200), figure_id=FIG2, n_boot=1000)
    b = pmodel.breakeven
    add("power_breakeven", sec, "Power offset at which correction becomes beneficial (crossover of the corrected and "
        "raw predictions; 68 % calibration-bootstrap interval)", b["value"], low=b["lower"], high=b["upper"],
        display="%", function="src.analysis.error_injection.power_model.analyze_power_model (breakeven)",
        data="power-model calibration runs of src.analysis.error_injection.power_model")

    kick = analyze_kick_sweep(figure_id=FIG2, n_boot=1000)
    kfun = "src.analysis.error_injection.kick_sweep.analyze_kick_sweep"
    kdata = f"kick sweep RIDs {SCAN_RIDS[0]}-{SCAN_RIDS[-1]}; displacement calibration RID 113477"
    j = int(np.argmin(np.abs(kick.alpha - 1.12)))  # the kick point quoted in the text
    rel = kick.alpha_per_us_err / kick.alpha_per_us
    add("kick_quoted_alpha", sec, "Mid-gate kick displacement |α| of the quoted point (kick time times the "
        "calibrated displacement rate)", kick.alpha[j], err=kick.alpha[j] * rel, display="",
        function=f"{kfun} (alpha)", data=kdata)
    for name in ("raw", "corrected"):
        f = kick.fidelity[name][j]
        m, pl = kick.fidelity_err_minus[name][j], kick.fidelity_err_plus[name][j]
        add(f"kick_fidelity_{name}", sec, f"Bell fidelity at the quoted kick, {name}", f, low=f - m, high=f + pl,
            display="%", function=f"{kfun} (fidelity {name})", data=kdata)
    add("kick_detected_fidelity_min", sec, "Lowest error-detected Bell fidelity over the kick range",
        float(np.min(kick.fidelity["detected"])), display="%", sig=3, function=f"{kfun} (fidelity detected)",
        data=kdata)
    k0 = int(np.argmin(kick.alpha))
    add("kick_rejected_no_kick", sec, "Rejected fraction without a kick", kick.erasure["detected"][k0], display="%",
        sig=1, function=f"{kfun} (erasure detected)", data=kdata)
    add("kick_rejected_max", sec, "Largest rejected fraction over the kick range",
        float(np.max(kick.erasure["detected"])), display="%", sig=2, function=f"{kfun} (erasure detected)",
        data=kdata)
    kmodel = analyze_kick_model(np.linspace(0.0, KICK_MAX_US, 200),
                                [load_experiment(rid, figure_id=FIG2) for rid in SCAN_RIDS], figure_id=FIG2,
                                n_boot=1000)
    c = kmodel.breakeven
    samples = np.asarray(c["samples"]) * np.random.default_rng(281).normal(kick.alpha_per_us, kick.alpha_per_us_err,
                                                                           len(c["samples"]))
    lo, hi = np.percentile(samples, [15.87, 84.13])
    kfun_m = ("src.analysis.error_injection.kick_model.analyze_kick_model (breakeven, times the displacement rate with "
              "its error, as Fig. 2)")
    add("kick_breakeven", sec, "Kick |α| above which recovery lowers the error (crossover of the corrected and raw "
        "predictions; 68 % interval)", c["value"] * kick.alpha_per_us, low=lo, high=hi, display="",
        function=kfun_m, data="kick-model calibration runs of src.analysis.error_injection.kick_model",
        context="also the Fig. 2 caption")


# ----------------------------------------------------------------------------------------------------------------
# Single-qubit gates (Fig. 3)


def fig3_numbers():
    from figures.methods.fig_single_qubit_gates import clifford_summary, hardware_settings, load_clifford_table
    from src.analysis.single_qubit.clifford_rb import fit_clifford_rb
    from src.analysis.single_qubit.rb_qec import DEFAULT_QEC_RIDS, analyze_rb_qec
    from src.analysis.single_qubit.t_gate import analyze_t_gate_calibration
    from src.analysis.single_qubit.xdetect_clifford_rb import RIDS as XRIDS, analyze_xdetect_rb

    sec = "Universal single-qubit gates"
    rids = (110712, 110720, 110728, 110736)
    crb = fit_clifford_rb(rids)
    cfun = "src.analysis.single_qubit.clifford_rb.fit_clifford_rb"
    cdata = f"Clifford RB RIDs {', '.join(map(str, rids))}"
    lg = crb.subspaces["logical"]
    add("clifford_fidelity_logical", sec, "Error-tolerant logical Clifford fidelity, logical shell", lg.fidelity,
        err=lg.fidelity_err, display="%", function=f"{cfun} (logical)", data=cdata)
    blocks = [crb.subspaces[k] for k in ("logical", "first_order", "second_order")]
    add("clifford_fidelity_three_shell", sec, "Error-tolerant logical Clifford fidelity averaged over the three "
        "shells (mean; errors in quadrature / 3)", float(np.mean([b.fidelity for b in blocks])),
        err=float(np.sqrt(sum(b.fidelity_err ** 2 for b in blocks)) / 3), display="%",
        function=f"{cfun} (three-block average)", data=cdata)
    x = analyze_xdetect_rb(figure_id=FIG3).per_clifford()
    xfun = "src.analysis.single_qubit.xdetect_clifford_rb.analyze_xdetect_rb (per_clifford; 68 % parametric bootstrap)"
    xdata = f"RBQECXDetect RIDs {', '.join(map(str, XRIDS))}"
    v, lo, hi = x["post_selected_error"]
    add("xdetect_undetected_error_abstract", "Abstract", "Detection-only Clifford undetected error per gate", v,
        display="e-5", sig=2, function=xfun, data=xdata)
    for key, s in (("xdetect_undetected_error_intro", "Introduction"), ("xdetect_undetected_error", sec)):
        add(key, s, "Detection-only Clifford undetected error per gate", v, low=lo, high=hi, display="e-5",
            function=xfun, data=xdata)
    v, lo, hi = x["erasure"]
    add("xdetect_erasure_per_clifford", sec, "Detection-only Clifford erasure probability per Clifford", v, low=lo,
        high=hi, display="e-3", function=xfun, data=xdata)
    t = analyze_t_gate_calibration(111199)
    tfun = "src.analysis.single_qubit.t_gate.analyze_t_gate_calibration (Wilson 1σ intervals)"
    a = t.average_subspaces
    add("t_gate_fidelity_average", sec, "Logical T gate average fidelity over the three shells", a.f_state,
        low=a.f_state - a.f_state_err_minus, high=a.f_state + a.f_state_err_plus, display="%", function=tfun,
        data="RID 111199")
    e = t.subspaces["error_detected"]
    add("t_gate_fidelity_detected", sec, "Logical T gate fidelity with error detection (logical shell)", e.f_state,
        low=e.f_state - e.f_state_err_minus, high=e.f_state + e.f_state_err_plus, display="%", function=tfun,
        data="RID 111199")
    q = analyze_rb_qec(rids=DEFAULT_QEC_RIDS)
    qfun = "src.analysis.single_qubit.rb_qec.analyze_rb_qec (endpoint_summary, 15 Cliffords)"
    qdata = f"interleaved QEC scans RIDs {', '.join(map(str, DEFAULT_QEC_RIDS))}"
    ep = q.endpoint_summary()
    i = int(np.argmin(np.abs(np.array(ep["sigmas"]) - 0.125)))
    for key, name in (("qec_off", "raw"), ("qec_on", "with recovery"), ("qec_off_post", "error detected")):
        add(f"clifford_injected_fidelity_{key}", sec, f"Logical fidelity after 15 Cliffords at σ = 0.125 rad, {name}",
            1 - ep[key]["error_rates"][i], err=ep[key]["error_errs"][i], display="%", function=qfun, data=qdata)
    h = q.sources.healthy
    add("single_ion_recovery_overhead", sec, "Single-ion recovery overhead at no injected noise (σ = 0 QEC-on minus "
        "QEC-off intercept)", h[0], err=h[1], display="%",
        function="src.analysis.single_qubit.rb_qec.odd_robust_error_sources (healthy)", data=qdata,
        context="also Methods: Local recovery")
    s = clifford_summary(load_clifford_table(), hardware_settings())
    sfun = "figures.methods.fig_single_qubit_gates.clifford_summary (24 Cliffords, variant 'fast', timing of RID 110712)"
    sdata = "data/inputs/rb_odd_robust_clifford_pulses.json; archive of RID 110712"
    add("clifford_mean_pulses", sec, "Mean number of RF and Jz² pulses per error-tolerant logical Clifford",
        float(np.mean(s["n_pulses"])), units="pulses", display="pulses", sig=4, function=sfun, data=sdata)
    add("clifford_mean_duration", sec, "Mean duration of an error-tolerant logical Clifford",
        float(np.mean(s["total_us"])), units="µs", display="µs", sig=3, function=sfun, data=sdata)


# ----------------------------------------------------------------------------------------------------------------
# Supplementary: polarization, ion spacing


def supplement_numbers():
    from src.analysis.calibrations.polarization import analyze_polarization_experiments
    from src.analysis.calibrations.two_ion_displacement import f_mhz_to_d_um, fit_two_ion_displacement
    from src.data.loader import load_experiment

    fid = "supplement.fig_polarization_ratio"
    runs = [load_experiment(rid, figure_id=fid) for rid in (106287, 106284, 106274, 106283)]
    pol = analyze_polarization_experiments(*runs).ratio
    pfun = "src.analysis.calibrations.polarization.analyze_polarization_experiments (ratio)"
    pdata = "Raman spectra and Rabi flops RIDs 106287, 106284 (Δm = 2), 106274, 106283 (Δm = 1)"
    sec = "Supplementary: Bell-state error budget"
    add("polarization_rabi_ratio", sec, "Ratio of the |Δm| = 2 and |Δm| = 1 Raman Rabi frequencies", pol.rabi_ratio,
        err=pol.rabi_ratio_err, display="", function=pfun, data=pdata)
    add("polarization_extinction_db", sec, "Vertical-polarization extinction ratio (single active pathway)",
        abs(pol.suppression_db_single_pathway), err=pol.suppression_db_single_pathway_err, units="dB", display="dB",
        function=pfun, data=pdata)
    add("polarization_power_ratio", sec, "Bound on P_V/P_H (single active pathway)", pol.power_ratio_single_pathway,
        err=pol.power_ratio_single_pathway_err, display="e-4", function=pfun, data=pdata)
    eq = 525 * math.pi ** 2 / 64 * pol.power_ratio_single_pathway ** 4
    add("polarization_quadrupolar_bound", sec, "Quadrupolar-interaction error bound (525π²/64)(P_V/P_H)⁴", eq,
        display="sci", sig=2, function=pfun + " and the bound formula of the Supplementary Information", data=pdata)

    disp = fit_two_ion_displacement()
    dfun = "src.analysis.calibrations.two_ion_displacement.fit_two_ion_displacement"
    ddata = "MotionalCoherentStateAlphaVsPulseTime runs RIDs 99590-99710 (23-24 Aug 2026)"
    ssec = "Supplementary: Ion spacing"
    add("raman_effective_wavelength", ssec, "Effective Raman wavelength along the trap axis (joint COM and stretch "
        "displacement-rate fit)", disp.lambda_eff * 1e9, err=disp.lambda_eff_err * 1e9, units="nm", display="nm",
        function=dfun, data=ddata)
    add("raman_wavelength_ratio", ssec, "Effective over nominal Raman wavelength", disp.lambda_ratio,
        err=disp.lambda_ratio_err, display="", function=dfun, data=ddata)
    up = [u for u in disp.str_upper if np.isfinite(u)]
    if up:
        add("stretch_rate_upper_limit", ssec, "95 % upper limit of the stretch displacement rate consistent with zero "
            "(1.614 MHz point)", up[0] / 1e3, units="10³ s⁻¹", display="× 10³ s⁻¹", sig=2,
            function=f"{dfun} (str_upper)", data=ddata)
    add("ion_spacing_prefactor", ssec, "Inter-ion distance at a 1 MHz COM frequency", float(f_mhz_to_d_um(1.0)),
        units="µm", display="µm", sig=3, function="src.analysis.calibrations.two_ion_displacement.f_mhz_to_d_um", data="40Ca+ mass "
        "and charge")


# ----------------------------------------------------------------------------------------------------------------
# Output


def write_outputs():
    order = {s: i for i, s in enumerate(SECTIONS)}
    ENTRIES.sort(key=lambda e: order[e["section"]])  # stable: keeps the order within a section
    meta = dict(description=("Numbers quoted in the manuscript text, computed by the analysis functions of this "
                             "repository. value/uncertainty/low/high are in 'units' ('1': a fraction or probability). "
                             "'manuscript' is the value formatted as the manuscript quotes it; 'source' names the "
                             "producing function and the data set."),
                generated_by="scripts/make_manuscript_numbers.py", entries=len(ENTRIES))
    out = ROOT / "results/manuscript_numbers.json"
    out.write_text(json.dumps(dict(meta=meta, numbers=ENTRIES), indent=1, ensure_ascii=False) + "\n")

    def cell(x):
        return "" if x is None else str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["# Numbers quoted in the manuscript", "",
             f"{len(ENTRIES)} numbers computed by `scripts/make_manuscript_numbers.py`.",
             "Uncertainties are 1σ (intervals as +upper/−lower).", ""]
    for section in SECTIONS:
        rows = [e for e in ENTRIES if e["section"] == section]
        if not rows:
            continue
        lines += [f"## {section}", "", "| Quantity | Value | Key | Source |", "| --- | --- | --- | --- |"]
        for e in rows:
            desc = e["description"] + (f" ({e['context']})" if e.get("context") else "")
            if e.get("note"):
                desc += f". Note: {e['note']}"
            src = f"`{e['source']['function']}`; {e['source']['data']}"
            lines.append(f"| {cell(desc)} | {cell(e['manuscript'])} | `{e['key']}` | {cell(src)} |")
        lines.append("")
    (ROOT / "results/manuscript_numbers.md").write_text("\n".join(lines))
    return out


def main():
    from src.analysis.error_budget.ssb_budget import build_ssb_budget

    budget = build_ssb_budget()
    ssb_numbers(budget)
    ssb_table(budget)
    ssb_calibrations(budget)
    bell_numbers()
    fig2_numbers()
    fig3_numbers()
    supplement_numbers()
    out = write_outputs()
    print(f"{len(ENTRIES)} numbers written to {out.relative_to(ROOT)} and results/manuscript_numbers.md")


if __name__ == "__main__":
    main()
