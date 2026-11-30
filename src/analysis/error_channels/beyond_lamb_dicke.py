"""Out-of-Lamb-Dicke (OOLD) logical-gate simulation of an applied smooth-gate DMA waveform.

The two echoed loops act on the COM mode (motional vacuum) through the first-order
Lamb-Dicke force (LD1) and through the exact displacement operator (all orders), in an
80-level Fock space (Julia ``GateSimulation.simulate_applied_oold``, ``julia/rid_oold.jl``).
The force is calibrated by a bounded scalar minimization of the exact-order Bell infidelity.

* RID 114204: archived waveform, with phase-space trajectories (``get_experimental_oold``).
* Bell-state budget: the RID 107669 waveform rebuilt at the mean loop time (``mean_loop_oold_row``).

Results are cached as ``results/simulations/oold_rids_{rid}_{key}.{json,npz}``.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.optimize import minimize_scalar

from src.data.loader import load_experiment
from src.analysis.gate_sequence.applied_waveform import ASF_FULL_SCALE, FREQUENCY_LAG_S, _detuning_hz, applied_waveform
from src.simulation.julia_bridge import GATE_SIMULATION_SOURCES, SIMULATION_DIR, get_julia_session, julia_source_digest
from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_recovery

FIGURE_ID = "methods.fig_error_budget_calibrations"
MODEL = "applied-dma-waveform-exact-ld-loop-calibration-v1"
QEC_VERSION = "spin-cat-I-Jz-Jz2-phase-fixed-v1"
APPLIED_RID = 114204
BELL_REFERENCE_RID = 107669
CASE_NAME = "erasure_converted"
ORDERS = ("ld1", "exact")


def logical_metrics_from_oold_branches(branches: np.ndarray, detuning_sign=-1) -> dict:
    """Recover the full two-ion state from the 11 complex motional branches.

    Branch columns are M=-5,...,+5, with the same RF-echo toggling frame and
    ideal geometric phase as the original raw/postselected calculation.
    """
    branches = np.asarray(branches, dtype=complex)
    if branches.ndim != 2 or branches.shape[1] != 11:
        raise ValueError("Expected motional-by-11 complex branch amplitudes")
    if not np.allclose(np.sum(abs(branches)**2, axis=0), 1., rtol=0, atol=1e-8):
        raise ValueError("Each motional branch must be normalized")
    code, _ = spin_cat_recovery()
    initial = np.kron(code[:, 0], code[:, 0])
    z_index = np.arange(6)
    collective = (5-z_index[:, None]-z_index[None, :]).ravel()
    amplitudes = initial[:, None] * branches[:, collective+5].T
    target = initial * np.exp(-1j*detuning_sign*np.pi/2*collective**2)
    return analyze_spin_cat_purification(amplitudes, target)


def _complete_qec(result: dict, saved: dict, final_branches=None) -> bool:
    """Add the phase-resolved QEC metrics from the final motional branches."""
    keys = {order: f"{order}_final_motional_branches" for order in ORDERS}
    if (result.get("qec", {}).get("version") == QEC_VERSION
            and all(key in saved for key in keys.values())):
        return False
    if final_branches is None and not all(key in saved for key in keys.values()):
        raise ValueError("Final motional branches are missing; rerun the simulation with --recompute")
    settings = result["settings"]
    comparisons = {}
    for order, key in keys.items():
        branches = np.asarray(final_branches[order], dtype=complex) if final_branches is not None else saved[key]
        computed = logical_metrics_from_oold_branches(branches, settings["detuning_sign"])
        metrics = result["metrics"][order]
        differences = {name: abs(computed[name]-metrics[name])
            for name in ("infidelity", "erasure_probability", "postselected_infidelity")}
        if max(differences.values()) > 1e-8:
            raise RuntimeError(f"Phase-resolved state disagrees with cached {order} metrics: {differences}")
        comparisons[order] = differences
        for name in ("error_corrected_fidelity", "error_corrected_infidelity",
                     "qec_recovered_trace", "qec_error_by_syndrome"):
            metrics[name] = computed[name]
        saved[key] = branches
    result["qec"] = dict(version=QEC_VERSION,
        definition="Ideal local CPTP recovery of I, Jz, and Jz² syndromes; all nine syndrome pairs retained; no postselection or recovery-operation error",
        phase_convention="Syndrome vectors constructed by acting Jz and (Jz²-5/4) on the phase-fixed codewords",
        final_state_keys=list(keys.values()),
        cached_raw_metric_agreement=comparisons)
    return True


def load_applied_settings(rid: int = APPLIED_RID) -> dict:
    """Programmed settings and the applied DMA waveform (under ``waveform``) of ``rid``."""
    run = load_experiment(rid, figure_id=FIGURE_ID)
    wave = applied_waveform(run)
    flat_time = wave["pulse_time"] * (1-2*wave["ramp_frac"])
    arrays = {name: np.asarray(wave[name], dtype=float) for name in
              ("amplitude_start_us", "amplitude", "detuning_start_us", "detuning_hz")}
    return dict(
        source_rids=[rid], pulse_time=wave["pulse_time"], ramp_frac=wave["ramp_frac"],
        min_det=wave["min_det"], max_det=wave["max_det"], com_frequency_hz=wave["com_frequency_hz"],
        detuning_sign=-1, detuning_bounds_hz=[wave["min_det"]/flat_time, wave["max_det"]/flat_time],
        min_applied_detuning_hz=wave["min_applied_detuning_hz"],
        max_applied_detuning_hz=wave["max_applied_detuning_hz"],
        dma_loop_s=wave["duration_us"]*1e-6, n_samples=len(arrays["amplitude"]),
        waveform_sha256=hashlib.sha256(b"".join(a.tobytes() for a in arrays.values())).hexdigest(),
        detuning_timebase="flat portion of loop",
        amplitude_convention="sqrt(inverse-LUT Rabi fraction of the 15-bit amplitude words), 100 ns holds",
        calibration="noiseless exact-order logical gate at the applied waveform; first entangling branch",
        waveform=arrays,
    )


def applied_gate_groups() -> dict:
    return {CASE_NAME: load_applied_settings()}


def trajectory_times_us(duration_us, n_pts=2001, start_window_us=6., end_window_us=8., step_us=.01):
    """Uniform output grid, replaced by ``step_us`` sampling where the loop starts and ends near the origin."""
    uniform = np.linspace(0, duration_us, n_pts)
    uniform = uniform[(uniform > start_window_us) & (uniform < duration_us - end_window_us)]
    start = np.arange(0, start_window_us, step_us)
    end = duration_us - np.arange(0, end_window_us, step_us)
    return np.unique(np.concatenate([uniform, start, end]))


def simulate_gate_settings(settings: dict, *, recompute=False, n_cutoff=80, n_pts=2001,
                           phase_samples=160001, tolerance=1e-10, band_tolerance=1e-12,
                           start_window_us=6., end_window_us=8., step_us=.01) -> tuple[dict, dict]:
    """Calibrate the force and propagate ``settings`` (LD1 and exact order); returns (traces, result).

    Cached by all physical and numerical settings and the Julia sources; ``n_pts`` sets the
    output grid of the phase-space trajectories (``traces``).
    """
    waveform = settings["waveform"]
    public = {k: v for k, v in settings.items() if k != "waveform"}
    key = dict(settings=public, model=MODEL, n_cutoff=n_cutoff, n_pts=n_pts,
               phase_samples=phase_samples, tolerance=tolerance, band_tolerance=band_tolerance,
               dense_windows_us=[start_window_us, end_window_us, step_us],
               julia_sha256=julia_source_digest(*GATE_SIMULATION_SOURCES))
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    prefix = SIMULATION_DIR / f"oold_rids_{settings['source_rids'][0]}_{digest}"
    result_file, trace_file = prefix.with_suffix(".json"), prefix.with_suffix(".npz")
    if result_file.exists() and trace_file.exists() and not recompute:
        result = json.loads(result_file.read_text())
        with np.load(trace_file) as saved:
            traces = {order: {m: {axis: saved[f"{order}_m{m}_{axis}"] for axis in ("x", "p", "t")}
                              for m in range(-5, 6)} for order in ORDERS}
            arrays = {name: saved[name] for name in saved.files}
        if _complete_qec(result, arrays):
            np.savez_compressed(trace_file, **arrays)
            result_file.write_text(json.dumps(result, indent=2)+"\n")
        return traces, result

    jl = get_julia_session(f"beyond-Lamb-Dicke gate, RID {settings['source_rids'][0]}")
    gate = jl.GateSimulation
    arguments = (waveform["amplitude_start_us"], waveform["amplitude"],
                 waveform["detuning_start_us"], waveform["detuning_hz"])
    duration_us = settings["dma_loop_s"]*1e6
    options = dict(n_cutoff=n_cutoff, tolerance=tolerance, band_tolerance=band_tolerance,
                   com_frequency_hz=settings["com_frequency_hz"], detuning_sign=settings["detuning_sign"])
    force = gate.applied_unit_force(gate.applied_drive(*arguments, detuning_sign=settings["detuning_sign"]),
                                    duration_us, phase_samples=phase_samples)
    eta = float(gate.EntanglingGateLindblad.ld_param(2*np.pi*settings["com_frequency_hz"]))
    initial_rabi = 2*float(force)/(eta*1e-6)
    evaluations = []

    def objective(scale):
        _, metrics = gate.simulate_applied_oold(initial_rabi*float(scale), *arguments, duration_us,
            n_pts=2, ld_orders=jl.seval("(:exact,)"), **options)
        infidelity = float(metrics["exact"]["infidelity"])
        evaluations.append(dict(scale=float(scale), infidelity=infidelity))
        return infidelity

    optimum = minimize_scalar(objective, bounds=(0.97, 1.05), method="bounded",
                              options={"xatol": 1e-7, "maxiter": 30})
    if not optimum.success or min(optimum.x-.97, 1.05-optimum.x) < 1e-4:
        raise RuntimeError("Exact-order force calibration did not find an interior first-branch optimum")
    rabi = initial_rabi * optimum.x
    calibration = dict(initial_ld1_rabi_rad_s=initial_rabi, scale=float(optimum.x), evaluations=evaluations)
    trajectories, metrics, branches = gate.simulate_applied_oold(rabi, *arguments, duration_us,
        output_times=trajectory_times_us(duration_us, n_pts, start_window_us, end_window_us, step_us),
        return_branches=True, ld_orders=jl.seval("(1, :exact)"), **options)
    traces, saved = {}, {}
    for order in ORDERS:
        traces[order] = {}
        for m in range(-5, 6):
            traces[order][m] = {}
            for axis in ("x", "p", "t"):
                array = np.asarray(trajectories[order][m][axis], dtype=float)
                traces[order][m][axis] = array
                saved[f"{order}_m{m}_{axis}"] = array
    result = dict(key, cache_key=digest, calibrated_rabi_rad_s=float(rabi),
                  calibration=calibration, metrics={order: {
        str(k): float(v) for k, v in metrics[order].items()} for order in ORDERS})
    _complete_qec(result, saved, final_branches=branches)
    SIMULATION_DIR.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(trace_file, **saved)
    return traces, result


def get_experimental_oold(*, recompute=False) -> dict:
    return {name: simulate_gate_settings(settings, recompute=recompute)
            for name, settings in applied_gate_groups().items()}


def mean_loop_settings(pulse_time_s: float, figure_id=FIGURE_ID) -> dict:
    """Smooth-gate DMA waveform of reference RID 107669 rebuilt at loop time ``pulse_time_s``.

    Same programmed shape as ``applied_waveform.applied_waveform``, with the inverse
    Jz² amplitude LUT and full-scale amplitude used by RID 107669
    (``pulse_timeline.reference_datasets``); all other settings of RID 107669.
    """
    from config.motional import COM_FREQUENCY_HZ
    from src.analysis.gate_sequence.pulse_timeline import _command_amplitude, dma_sample_starts, load_gate_params, smooth_gate_fraction
    from src.analysis.gate_sequence.simulation_timing import retimed_run

    run = retimed_run(BELL_REFERENCE_RID, pulse_time_s, figure_id=figure_id)
    prefix = "logical_qubit_gate.LogicalQubitGate."
    if run.params[prefix + "pulse_shape"] != "OxSmooth":
        raise ValueError("Only the OxSmooth DMA waveform is reconstructed")
    min_det, max_det = (float(run.params[prefix + name]) for name in ("min_det", "max_det"))
    p = load_gate_params(run)
    times, fraction = smooth_gate_fraction(p.pulse_time, p.ramp_frac)
    asf = np.round(_command_amplitude(fraction, p.amp_lut, p.amp_lut_fraction) * ASF_FULL_SCALE)
    starts, duration = dma_sample_starts(asf, round(p.raman0_amplitude * ASF_FULL_SCALE))
    order = np.argsort(p.amp_lut)
    forward = np.maximum.accumulate(np.clip(p.amp_lut_fraction[order], 0, 1))
    delivered = np.interp(asf / ASF_FULL_SCALE, p.amp_lut[order], forward)
    wave = dict(amplitude_start_us=starts / 1e-6, amplitude=np.sqrt(delivered),
                detuning_start_us=(starts + FREQUENCY_LAG_S) / 1e-6,
                detuning_hz=_detuning_hz(times, p.pulse_time, p.ramp_frac, min_det, max_det))
    return dict(source_rids=[BELL_REFERENCE_RID], pulse_time=p.pulse_time, ramp_frac=p.ramp_frac,
        min_det=min_det, max_det=max_det, com_frequency_hz=COM_FREQUENCY_HZ, detuning_sign=-1,
        dma_loop_s=duration, n_samples=len(asf), waveform=wave,
        waveform_sha256=hashlib.sha256(b"".join(v.tobytes() for v in wave.values())).hexdigest(),
        calibration="RID 107669 waveform rebuilt at the mean loop time; exact-order force optimized on the first entangling branch")


def mean_loop_oold_row(pulse_time_s: float, figure_id=FIGURE_ID) -> dict:
    """Bell-budget row: exact-order raw, ideal-QEC and error-detected OOLD infidelities (no uncertainty)."""
    from src.analysis.error_budget.bell_channels import metric, row

    _, result = simulate_gate_settings(mean_loop_settings(pulse_time_s, figure_id), n_pts=2)
    exact = result["metrics"]["exact"]
    return row("oold", "Out of Lamb\u2013Dicke regime",
               dict(raw=metric(exact["infidelity"]), error_corrected=metric(exact["error_corrected_infidelity"]),
                    error_detected=metric(exact["postselected_infidelity"])),
               calibrated_rabi_rad_s=result["calibrated_rabi_rad_s"], source_cache_key=result["cache_key"])
