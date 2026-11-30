"""Measured common Raman phase noise (beam-path displacement) in the echoed COM logical gate.

The six interferometer records in ``data/inputs/beam_path_displacement/`` give the optical
path displacement x(t); the Raman beat phase is 2π x(t)/λ with λ = 859 nm/√2. Julia
(``DopplerSimulation.simulate_windows``, ``julia/doppler_simulation.jl``) integrates the exact
first-order LD, motional-RWA force model through each sampled window. Python loads the
records, constructs C2 cubic interpolants, samples time windows (fixed seed) and evaluates
the resulting internal states against the noise-free gate. Studies are cached as
``results/simulations/doppler_simulation_{key}.json``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from config import DATA_DIR, REPO_ROOT
from config.motional import COM_FREQUENCY_HZ, STRETCH_FREQUENCY_HZ
from src.analysis.gate_sequence.simulation_timing import gate_timing
from src.simulation.spin_cat_code import analyze_spin_cat_purification, jx_eigenbasis_unitary

DEFAULT_DATA_DIR = DATA_DIR / "inputs" / "beam_path_displacement"
DEFAULT_WAVELENGTH_M = 859e-9 / np.sqrt(2)
RECOVERY_MODEL = "phase-fixed-local-I-Jz-Jz2-v1"


def load_displacement(path: Path) -> tuple[np.ndarray, np.ndarray, CubicSpline]:
    """Read SI units and construct an interpolant that forbids extrapolation."""
    with np.load(path, allow_pickle=False) as data:
        time = np.asarray(data["time_s"], dtype=float)
        displacement = np.asarray(data["displacement_m"], dtype=float)
    if (time.ndim != 1 or displacement.shape != time.shape or len(time) < 4
            or not np.all(np.isfinite(time)) or not np.all(np.isfinite(displacement))
            or np.any(np.diff(time) <= 0)):
        raise ValueError(f"Invalid displacement record: {path}")
    return time, displacement, CubicSpline(time, displacement, extrapolate=False)


def sample_windows(records: list[tuple[Path, np.ndarray]], n_samples: int,
                   duration_s: float, seed: int) -> list[dict]:
    """Uniformly sample a record, then a start in [first, last - duration]."""
    if not records or n_samples < 1 or duration_s <= 0:
        raise ValueError("Need records, a positive sample count, and a positive duration")
    if any(time[-1] - time[0] < duration_s for _, time in records):
        raise ValueError("A displacement record is shorter than the complete gate")
    rng = np.random.default_rng(seed)
    windows = []
    for idx, record_idx in enumerate(rng.integers(len(records), size=n_samples)):
        path, time = records[record_idx]
        start = float(rng.uniform(time[0], time[-1] - duration_s))
        windows.append({"sample": idx, "record_index": int(record_idx),
                        "source": path.name, "start_s": start,
                        "end_s": start + duration_s})
    return windows


def _purification_metrics(amplitudes: np.ndarray, reference: np.ndarray) -> dict:
    """Evaluate errors as orthogonal-state norms, retaining all nine syndromes."""
    metrics = analyze_spin_cat_purification(amplitudes, reference)
    u, _ = jx_eigenbasis_unitary()
    joint_populations = np.sum(abs(np.kron(u, u).conj().T @ amplitudes)**2, axis=1)
    erasure, infidelity = metrics["erasure_probability"], metrics["infidelity"]
    survival = float(np.clip(1 - erasure, 0, 1))
    return {
        "state_infidelity": infidelity,
        "erasure_probability": erasure,
        "logical_survival_probability": survival,
        "unflagged_error_probability": metrics["postselected_infidelity"] * survival if survival else 0.,
        "postselected_infidelity": metrics["postselected_infidelity"],
        "error_corrected_fidelity": metrics["error_corrected_fidelity"],
        "error_corrected_infidelity": metrics["error_corrected_infidelity"],
        "qec_recovered_trace": metrics["qec_recovered_trace"],
        "qec_error_by_syndrome": metrics["qec_error_by_syndrome"],
        "convertible_fraction": float(np.clip(erasure / infidelity, 0, 1)) if infidelity > 1e-14 else None,
        "jx_joint_populations": np.clip(joint_populations.reshape(6, 6), 0, 1).tolist(),
    }


def displacement_channel_metrics(alpha: complex, theta: float, reference: np.ndarray,
                                 *, quadrature_order: int = 32) -> tuple[dict, np.ndarray]:
    """Exact final spin channel, with stable raw, detected and ideal-QEC errors.

    Motion traced out gives exp[-|alpha|²(M-N)²/2], equivalently a common
    Gaussian z rotation with variance |alpha|². Gauss-Hermite nodes purify
    this channel; include the geometric phase error theta+pi/2 before QEC.
    The final RF echo flips M but preserves M² and this symmetric phase
    distribution. The reference retains the noiseless gate's Bell phase.
    """
    if (not np.isfinite(alpha) or not np.isfinite(theta) or
            not isinstance(quadrature_order, int) or quadrature_order < 8):
        raise ValueError("Require finite displacement/phase and quadrature order >=8")
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
    m = (5 - np.arange(6)[:, None] - np.arange(6)[None, :]).ravel()
    rotations = np.sqrt(2) * abs(alpha) * nodes
    amplitudes = reference[:, None] * np.exp(1j * (
        (theta + np.pi/2) * m[:, None]**2 + m[:, None] * rotations[None, :]))
    amplitudes *= np.sqrt(weights / np.sqrt(np.pi))[None, :]
    return _purification_metrics(amplitudes, reference), amplitudes @ amplitudes.conj().T


def summarize(samples: list[dict]) -> dict:
    """Monte Carlo SEMs describe window sampling, not measurement calibration."""
    keys = ("state_infidelity", "erasure_probability", "unflagged_error_probability",
            "postselected_infidelity", "phase_span_rad", "doppler_rms_hz")
    if "average_gate_infidelity" in samples[0]:
        keys += ("average_gate_infidelity", "average_gate_erasure_probability",)
    if "error_corrected_infidelity" in samples[0]:
        keys += ("error_corrected_infidelity", "error_corrected_fidelity",)
    result = {}
    for key in keys:
        values = np.array([s[key] for s in samples], dtype=float)
        result[key] = {"mean": float(np.mean(values)),
                       "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                       "sem": float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0,
                       "min": float(np.min(values)), "max": float(np.max(values))}
    error = sum(s["state_infidelity"] for s in samples)
    result["convertible_fraction"] = sum(s["erasure_probability"] for s in samples) / error if error > 1e-14 else None
    # Postselect the mixture of all sampled shots (weight by acceptance).
    result["pooled_postselected_infidelity"] = (
        sum(s["unflagged_error_probability"] for s in samples)
        / sum(s["logical_survival_probability"] for s in samples))
    # Delta-method SEM for a ratio: acceptance and wrong-state probability
    # come from the same window, so their covariance must be retained.
    residuals = np.array([s["unflagged_error_probability"] -
        result["pooled_postselected_infidelity"] * s["logical_survival_probability"] for s in samples])
    mean_acceptance = np.mean([s["logical_survival_probability"] for s in samples])
    result["pooled_postselected_infidelity_sem"] = (
        float(np.std(residuals, ddof=1) / (np.sqrt(len(samples)) * mean_acceptance))
        if len(samples) > 1 else 0.)
    if "error_corrected_infidelity" in result:
        result["qec_infidelity_reduction_factor"] = (result["state_infidelity"]["mean"] /
            result["error_corrected_infidelity"]["mean"])
    return result


def average_gate_metrics(alpha: complex, theta: float) -> dict:
    """Haar-average gate fidelity, counting leakage as error (logical d=4).

    In the ideal gate's frame the channel is a Schur product with K.
    F_e = sum_ab K_ab P_aa P_bb/d² and mean survival
    S = sum_ab K_ab |P_ab|²/d, where P projects onto the Jx code.
    Haar-average fidelity, including leakage, is (d F_e + S)/(d+1).
    """
    u, _ = jx_eigenbasis_unitary()
    single = u[:, [0, -1]] @ u[:, [0, -1]].conj().T
    projector = np.kron(single, single)
    projections = (np.repeat(np.arange(2.5, -3, -1), 6)
                   + np.tile(np.arange(2.5, -3, -1), 6))
    exponent = (-0.5 * abs(alpha)**2 * (projections[:, None] - projections[None, :])**2
                + 1j * (theta + np.pi / 2) * (projections[:, None]**2 - projections[None, :]**2))
    loss = -np.expm1(exponent).real
    weights = np.diag(projector).real / 4
    entanglement_error = float(weights @ loss @ weights)
    erasure = float(np.sum(loss * abs(projector)**2).real / 4)
    infidelity = (4 * entanglement_error + erasure) / 5
    return {"average_gate_infidelity": infidelity,
            "average_gate_erasure_probability": erasure,
            "entanglement_infidelity": entanglement_error}


JULIA_SOURCES = ("doppler_simulation.jl", "com_heating_simulation.jl", "EntanglingGateLindblad.jl")


def displacement_records(data_dir: Path = DEFAULT_DATA_DIR) -> list[Path]:
    paths = sorted(Path(data_dir).glob("*_displacement.npz"))
    if len(paths) != 6:
        raise ValueError(f"Expected six displacement records, found {len(paths)}")
    return paths


def displacement_study(timing: dict | None = None, *, n_samples: int = 200, seed: int = 20261014,
                       data_dir: Path = DEFAULT_DATA_DIR, wavelength_m: float = DEFAULT_WAVELENGTH_M,
                       max_step_s: float = 20e-9) -> dict:
    """``run_study`` for the loop time and echo interval of ``timing`` (default RID 107669), cached.

    Keyed by the loop time, echo interval and DMA tail, the sampling and integration settings,
    the SHA-256 of each record and the Julia sources.
    """
    from src.simulation.julia_bridge import GATE_SIMULATION_SOURCES, cached_simulation, julia_source_digest

    timing = dict(gate_timing() if timing is None else timing)
    key = dict(model="doppler-exact-ld1-rwa-phase-fixed-qec", n_samples=n_samples,
               timing={k: timing[k] for k in ("nominal_loop_s", "force_gap_s", "dma_tail_s")},
               seed=seed, wavelength_m=wavelength_m, max_step_s=max_step_s,
               records={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in displacement_records(data_dir)},
               julia_sha256=julia_source_digest(*JULIA_SOURCES, *GATE_SIMULATION_SOURCES))
    return cached_simulation("doppler_simulation", key, lambda: run_study(
        n_samples=n_samples, seed=seed, data_dir=data_dir, timing=timing,
        wavelength_m=wavelength_m, max_step_s=max_step_s))


def mean_loop_displacement_row(timing: dict) -> dict:
    """Bell-budget row: window-averaged raw and ideal-QEC infidelity (SEM over windows) and the
    pooled error-detected infidelity of all sampled shots."""
    from src.analysis.error_budget.bell_channels import metric, row

    summary = displacement_study(timing)["summary"]
    return row("displacement", "Displacement noise", dict(
        raw=metric(summary["state_infidelity"]["mean"], summary["state_infidelity"]["sem"]),
        error_corrected=metric(summary["error_corrected_infidelity"]["mean"],
                               summary["error_corrected_infidelity"]["sem"]),
        error_detected=metric(summary["pooled_postselected_infidelity"],
                              summary["pooled_postselected_infidelity_sem"])))


def run_study(*, n_samples: int = 200, seed: int = 20261014,
              data_dir: Path = DEFAULT_DATA_DIR, timing: dict | None = None,
              wavelength_m: float = DEFAULT_WAVELENGTH_M,
              max_step_s: float = 20e-9) -> dict:
    """Propagate ``n_samples`` random record windows through the gate; evaluate with ideal QEC.

    ``timing`` (``simulation_timing.run_timing``) supplies the loop time, the force-off
    interval between the loops and the DMA tail; default RID 107669.
    """
    timing = gate_timing() if timing is None else timing
    t_pulse_s, t_echo_s = timing["nominal_loop_s"], timing["force_gap_s"]
    if t_pulse_s <= 0 or t_echo_s < 0 or wavelength_m <= 0 or max_step_s <= 0:
        raise ValueError("Invalid gate or wavelength parameters")
    paths = displacement_records(data_dir)
    records = [(path, *load_displacement(path)) for path in paths]
    duration = 2 * t_pulse_s + t_echo_s + timing["dma_tail_s"]
    samples = sample_windows([(path, time) for path, time, _, _ in records], n_samples, duration, seed)

    from src.simulation.julia_bridge import get_julia_session
    jl = get_julia_session("displacement-noise study")
    if not bool(jl.seval("isdefined(Main, :DopplerSimulation)")):
        jl.seval(f'include("{(REPO_ROOT / "julia" / "doppler_simulation.jl").as_posix()}")')
    to_vector = jl.seval("x -> PythonCall.pyconvert(Vector{Float64}, x)")
    to_matrix = jl.seval("x -> PythonCall.pyconvert(Matrix{Float64}, x)")
    rhos = np.empty((n_samples, 36, 36), dtype=complex)
    provenance = []
    baseline = None
    validation = dict(quadrature_order=32, refined_quadrature_order=64,
        max_density_matrix_difference_from_julia=0., max_qec_trace_error=0.,
        max_quadrature_changes={key: 0. for key in
            ("state_infidelity", "error_corrected_infidelity", "postselected_infidelity")})
    for record_idx, (path, time, displacement, spline) in enumerate(records):
        ids = [k for k, s in enumerate(samples) if s["record_index"] == record_idx]
        provenance.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "samples": len(time), "first_time_s": float(time[0]),
                           "last_time_s": float(time[-1]), "median_dt_s": float(np.median(np.diff(time))),
                           "sampled_windows": len(ids)})
        if not ids:
            continue
        starts = np.array([samples[k]["start_s"] for k in ids])
        raw = jl.DopplerSimulation.simulate_windows(
            to_vector(time), to_matrix(spline.c), to_vector(starts),
            wavelength=float(wavelength_m), t_pulse=float(t_pulse_s),
            t_echo=float(t_echo_s), max_step_s=float(max_step_s))
        batch_rhos, reference, ideal, clean_rho, alphas, thetas, force, rabi, alpha0, theta0 = raw
        batch_rhos = np.asarray(batch_rhos)
        reference, ideal = np.asarray(reference), np.asarray(ideal)
        if baseline is None:
            baseline, clean_channel = displacement_channel_metrics(complex(alpha0), float(theta0), reference)
            if np.max(abs(clean_channel - np.asarray(clean_rho))) > 1e-10:
                raise RuntimeError("Clean analytic spin channel disagrees with Julia state")
            if max(baseline[k] for k in ("state_infidelity", "error_corrected_infidelity",
                    "postselected_infidelity")) > 1e-12:
                raise RuntimeError("Noiseless gate or recovery fails the clean Bell control")
            baseline["infidelity_to_ideal_gate"] = float(max(0, 1 - np.vdot(ideal, np.asarray(clean_rho) @ ideal).real))
            baseline["force_peak_rad_s"] = float(force / t_pulse_s)
            baseline["rabi_peak_rad_s"] = float(rabi)
        for batch_idx, sample_idx in enumerate(ids):
            s = samples[sample_idx]
            rho = batch_rhos[:, :, batch_idx]
            rhos[sample_idx] = rho
            alpha, theta = complex(alphas[batch_idx]), float(thetas[batch_idx])
            metrics, channel_rho = displacement_channel_metrics(alpha, theta, reference)
            refined, _ = displacement_channel_metrics(alpha, theta, reference, quadrature_order=64)
            difference = float(np.max(abs(channel_rho - rho)))
            validation["max_density_matrix_difference_from_julia"] = max(
                validation["max_density_matrix_difference_from_julia"], difference)
            if difference > 1e-10:
                raise RuntimeError("Gaussian spin channel disagrees with propagated Julia state")
            validation["max_qec_trace_error"] = max(validation["max_qec_trace_error"],
                abs(metrics["qec_recovered_trace"] - 1))
            for key in validation["max_quadrature_changes"]:
                validation["max_quadrature_changes"][key] = max(
                    validation["max_quadrature_changes"][key], abs(metrics[key] - refined[key]))
            s.update(metrics)
            s["excess_state_infidelity"] = s["state_infidelity"] - baseline["state_infidelity"]
            s["excess_erasure_probability"] = s["erasure_probability"] - baseline["erasure_probability"]
            s["residual_alpha_per_unit_spin"] = [alpha.real, alpha.imag]
            s["geometric_phase_rad"] = theta
            s.update(average_gate_metrics(alpha, s["geometric_phase_rad"]))
            grid = np.linspace(s["start_s"], s["end_s"], int(np.ceil(duration / 40e-9)) + 1)
            phi = 2 * np.pi / wavelength_m * (spline(grid) - spline(s["start_s"]))
            doppler = spline(grid, 1) / wavelength_m
            s["phase_span_rad"] = float(np.ptp(phi))
            s["doppler_rms_hz"] = float(np.sqrt(np.mean(doppler**2)))
        print(f"Simulated {len(ids)} windows from {path.name}", flush=True)

    result = {
        "schema_version": 3,
        "model": "Exact driven oscillator, first-order LD, motional RWA; common displacement on both ions",
        "metric": "State infidelity for initial |-5/2>_x ⊗ |-5/2>_x and Haar-average logical gate infidelity relative to the noise-free echoed gate; motion traced out",
        "assumptions": ["Motional ground state; COM mode only; no other noise",
                        "C2 cubic interpolation with no extrapolation or additional filtering",
                        "Controlled nominal interaction-picture beat phase reset between loops",
                        "Ideal RF Ry(pi) on both ions with Raman fields off for the full echo interval",
                        "Measured displacement phase advances throughout the echo interval",
                        "Perfect final flag if either ion is outside Jx = ±5/2",
                        "Ideal instantaneous local CPTP recovery of I, Jz, Jz²; all nine syndrome pairs retained, no rejected shots or operation errors",
                        "Reported corrected fidelity is for the prepared entangled state; the Haar-average gate metric remains uncorrected",
                        "Gate timing comes from the exact accepted-trial timeline (simulation_timing)",
                        "The six records are representative of the displacement during the gate and their calibration is accurate"],
        "recovery": dict(model=RECOVERY_MODEL,
            code="C = exp(-i*pi*Jy/2)[:,[0,5]] in descending Jz order",
            syndrome_basis="E0=C; E1=Jz*C/sqrt(5/4); E2=(Jz²-5/4)*C/sqrt(5/2)",
            kraus="Ki = Ei†; recovery = sum_ij (Ki⊗Kj) rho (Ki⊗Kj)†",
            target="Same noiseless phase-matched Bell target for raw, corrected and detected metrics",
            normalization="Unconditional, trace preserving; all nine outcomes retained",
            error_evaluation="Squared norms orthogonal to the reference, using Gaussian purification; no 1-F cancellation"),
        "parameters": {"timing": timing, "n_samples": n_samples, "seed": seed, "wavelength_m": wavelength_m,
                       "com_frequency_hz": COM_FREQUENCY_HZ,
                       "stretch_frequency_hz": STRETCH_FREQUENCY_HZ,
                       "t_pulse_s": t_pulse_s, "t_echo_s": t_echo_s, "total_time_s": duration,
                       "max_step_s": max_step_s, "reltol": 1e-10, "abstol": 1e-12,
                       "ramp_fraction": 0.05, "delta_min": 1.2, "delta_max": 9.0},
        "sources": provenance, "baseline": baseline, "summary": summarize(samples),
        "samples": samples, "validation": validation,
        "implementation_sha256": {str(path.relative_to(REPO_ROOT)):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                REPO_ROOT / "src/analysis/error_channels/beam_path_displacement.py", REPO_ROOT / "julia/doppler_simulation.jl",
                REPO_ROOT / "src/simulation/spin_cat_code.py",
                REPO_ROOT / "src/analysis/gate_sequence/simulation_timing.py",
                REPO_ROOT / "src/analysis/gate_sequence/pulse_timeline.py",
                REPO_ROOT / "data/inputs/detection_times_107669.json")},
    }
    return result
