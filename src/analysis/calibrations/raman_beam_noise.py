"""Independent shot-to-shot Raman pulse-area noise from the single-ion Rabi scans.

The Gaussian decay model of ``src.analysis.calibrations.jz2_rabi`` attributes the envelope to
quasistatic fluctuations. Beam 0 and beam 1 fluctuate independently;
each beam's fractional fluctuation is shared by the ions and all pulses within
one shot. Areas for the SAME beam add before variances from DIFFERENT beams add.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np

from src.analysis.gate_sequence.simulation_timing import gate_timing
from src.analysis.calibrations.jz2_rabi import analyze_jz2_rabi_four_runs
from src.data.loader import fetch_experiment

# Pulse sequence of the ARTIQ experiment code:
# NDScan/logical_qubit_gate.py, SmoothPulse.smooth_pulse_sequence;
# NDScan/mtdds_phaser_fragment.py, playback_dma_w_spin_echo;
# NDScan/jz2_pulse_time_calibration.py, Jz2CalibratedPulseFragment.
SEQUENCE_REVISION = "fddee3f5"
AMPLITUDE_ADVANCE_S = 200e-9
SQUARE_BEAM_PADDING_PER_LOOP_S = 4e-6  # 2 µs before + 2 µs after DMA playback

# Single-beam J_z^2 Rabi scans (beam 0, beam 1). One ion, so the decay is power noise
# alone; the matched two-ion scans (107333, 107334) add the static illumination
# difference, which the unequal-illumination row allocates separately.
AREA_NOISE_RIDS_ONE_ION = (107226, 107228)
AREA_NOISE_RIDS_TWO_ION = (107333, 107334)


def beam0_power_noise_reference(run) -> dict:
    """Reference exposure for expressing a Jz² width as equivalent power noise.

    The equivalent noise is a single fractional beam-0 power offset per shot,
    shared by both ions, both gate loops and the nominal compensation pulse.
    Beam 1 is held fixed. This maps only the tensor-light-shift error channel;
    changing actual gate power would also change the entangling force.
    """
    prefixes = ("logical_gate_qec.LogicalGateQEC.",
                "logical_qubit_gate.LogicalQubitGate.")
    prefix = next((p for p in prefixes if p + "pulse_shape" in run.params), None)
    if prefix is None or run.params[prefix + "pulse_shape"] != "OxSmooth":
        raise ValueError("Power-noise reference requires an OxSmooth gate")
    duration = float(run.params[prefix + "pulse_time"])
    ramp = float(run.params[prefix + "ramp_frac"])
    correction = float(run.params[prefix + "jz2_corr_angle"])
    if not (np.isfinite(duration) and np.isfinite(ramp) and np.isfinite(correction)
            and 0 < ramp < .5 and ramp * duration > AMPLITUDE_ADVANCE_S
            and correction >= 0):
        raise ValueError("Invalid gate exposure or compensation angle")
    with h5py.File(run.file_path, "r") as archive:
        pi_time = float(archive["archive/lines.raman0.pi_time"][()])
    if not np.isfinite(pi_time) or pi_time <= 0:
        raise ValueError("Require a positive archived beam-0 pi time")
    exposure = 2 * (duration * (1 - ramp) + AMPLITUDE_ADVANCE_S)
    gate_area = np.pi * exposure / (2 * pi_time)
    compensation = np.pi * correction
    return dict(source_rid=int(run.rid), beam=0,
                gate_exposure_s=exposure, archived_pi_time_s=pi_time,
                gate_area_rad=gate_area, compensation_area_rad=compensation,
                total_area_rad=gate_area + compensation,
                percent_per_rad=100 / (gate_area + compensation),
                source_hdf5_sha256=hashlib.sha256(Path(run.file_path).read_bytes()).hexdigest(),
                convention="Equivalent RMS beam-0 power noise, quasistatic through both loops and compensation; common to both ions; beam 1 fixed; Jz² channel only")


def independent_area_noise(areas_rad, fractional_std, fractional_std_errors) -> dict:
    """Combine two independent beam areas and propagate fitted-width errors.

    The supplied areas multiply Jz² in exp(-i*A*Jz²), in radians. Uncertainty
    propagation treats the independently fitted fractional noise widths as
    independent; mean pulse areas are held fixed.
    """
    areas, widths, errors = [np.asarray(v, dtype=float)
                             for v in (areas_rad, fractional_std, fractional_std_errors)]
    if any(v.shape != (2,) or not np.all(np.isfinite(v))
           for v in (areas, widths, errors)):
        raise ValueError("Require two finite areas, noise widths, and width errors")
    if np.any(widths < 0) or np.any(errors < 0):
        raise ValueError("Noise widths and errors must be nonnegative")
    contributions = areas * widths
    sigma = float(np.linalg.norm(contributions))
    dsigma = float(np.linalg.norm(areas**2 * widths * errors) / sigma) if sigma else 0.
    relative_phase = float(np.linalg.norm(widths))
    drelative_phase = float(np.linalg.norm(widths*errors) / relative_phase) if relative_phase else 0.
    return dict(sigma_angle_rad=sigma, sigma_angle_err_rad=dsigma,
                sigma_angle_by_beam_rad=np.abs(contributions).tolist(),
                relative_force_std=relative_phase / 2,
                relative_force_std_err=drelative_phase / 2,
                relative_geometric_phase_std=relative_phase,
                relative_geometric_phase_std_err=drelative_phase)


def ssb_raman_calibration() -> dict:
    """Temporal beam widths behind the SSB budget: one-ion single-beam Rabi fits
    of 18-19 Nov (``src.analysis.calibrations.raman_intensity_noise.raman_rabi_split``) at the exposure-weighted mean beam areas of
    the 69 SSB blocks (``src.analysis.error_budget.ssb_raman_rows.operating_point``)."""
    from src.analysis.calibrations.raman_intensity_noise import raman_rabi_split
    from src.analysis.error_budget.ssb_raman_rows import operating_point

    fits = raman_rabi_split()
    beams = [fits[name] for name in ("Raman0", "Raman1")]
    one_ion = [beam["one_ion"]["gaussian"] for beam in beams]
    noise = independent_area_noise(operating_point()["mean_beam_areas_rad"],
                                  [fit["sigma"] for fit in one_ion],
                                  [fit["sigma_err"] for fit in one_ion])
    return noise


def fit_raman_area_noise(*, figure_id: str) -> dict:
    """Fractional beam-area noise from the single-ion Rabi scans (Methods M4 panel a).

    Uncertainties are scaled by sqrt(reduced chi^2) when it exceeds one.
    """
    analysis = analyze_jz2_rabi_four_runs(
        rid_raman0_single=AREA_NOISE_RIDS_ONE_ION[0], rid_raman1_single=AREA_NOISE_RIDS_ONE_ION[1],
        rid_raman0_two=AREA_NOISE_RIDS_TWO_ION[0], rid_raman1_two=AREA_NOISE_RIDS_TWO_ION[1],
        figure_id=figure_id)
    beams = []
    for fit in (analysis.raman0_single, analysis.raman1_single):
        # Covariance order is Omega, sigma_Omega, t0, contrast, baseline.
        gradient = np.array([-fit.sigma_Omega_dim / fit.Omega_dim**2,
                             1 / fit.Omega_dim, 0., 0., 0.])
        variance = float(gradient @ fit.cov @ gradient) * max(1.0, fit.chi2_red)
        beams.append(dict(rid=fit.rid, beam=fit.beam_name,
            fractional_area_std=fit.relative_rabi_noise,
            fractional_area_std_err=float(np.sqrt(max(0., variance))),
            sigma_chi_rad_s=fit.sigma_chi, sigma_chi_err_rad_s=fit.sigma_chi_err,
            chi_rad_s=fit.chi, reduced_chi2=fit.chi2_red,
            source_hdf5_sha256=hashlib.sha256(fetch_experiment(fit.rid).read_bytes()).hexdigest(),
            fit_covariance=fit.cov.tolist()))
    return dict(beams=beams,
        model="Gaussian shot-to-shot fractional intensity/area noise, independent between beams",
        ion_correlation="Each beam's fractional fluctuation is common to both ions",
        temporal_correlation="One fractional fluctuation per beam per shot, shared by both gate loops and its compensation pulse",
        attribution="Single-ion scans: the Rabi decay is attributed to stochastic area spread. The extra decay of the matched two-ion scans is the static illumination difference, allocated in its own row, so the two rows do not double count.")


def gate_beam_areas(run, timing: dict | None = None) -> dict:
    """Read gate-era strengths and integrate the intended physical intensities.

    A single-beam pi time is a HALF revival: chi = pi/(2*t_pi). Beam 0 has
    sin² intensity edges advanced by 200 ns; beam 1 is rectangular and stays
    on for 2 µs either side of each DMA loop. The compensation parameter c
    requests theta_total=2*pi*c, whose physical Jz² coefficient is pi*c.
    Only the gate and compensation are included; parity analysis is separate.
    ``timing`` is the run's pulse timeline (default: ``gate_timing(run.rid)``).
    """
    timing = gate_timing(int(run.rid)) if timing is None else timing
    prefix = "logical_qubit_gate.LogicalQubitGate."
    if run.params[prefix+"pulse_shape"] != "OxSmooth":
        raise ValueError("Raman area estimate currently supports OxSmooth gates")
    duration = float(run.params[prefix+"pulse_time"])
    ramp = float(run.params[prefix+"ramp_frac"])
    if not 0 < ramp < .5 or ramp*duration <= AMPLITUDE_ADVANCE_S:
        raise ValueError("Invalid shaped intensity ramp")
    correction = float(run.params[prefix+"jz2_corr_angle"])
    if correction < 0:
        raise ValueError("Negative compensation angles are not implemented by this sequence")
    with h5py.File(run.file_path, "r") as archive:
        pi_times = [float(archive["archive"][f"lines.raman{i}.pi_time"][()]) for i in (0, 1)]
    if any(not np.isfinite(t) or t <= 0 for t in pi_times):
        raise ValueError("Require positive archived beam pi times")
    exposure = [2*(duration*(1-ramp)+AMPLITUDE_ADVANCE_S),
                2*timing["square_beam_loop_s"]]
    gate_angles = np.pi / (2*np.asarray(pi_times)) * exposure
    correction_angle = np.pi * correction
    return dict(timing=timing, source_rid=int(run.rid), loop_time_s=duration, ramp_fraction=ramp,
        archived_pi_times_s=pi_times, effective_gate_exposure_s=exposure,
        gate_areas_rad=gate_angles.tolist(), compensation_area_rad=correction_angle,
        total_areas_rad=[float(gate_angles[0]+correction_angle), float(gate_angles[1])],
        sequence_revision=SEQUENCE_REVISION,
        amplitude_advance_s=AMPLITUDE_ADVANCE_S,
        square_beam_padding_per_loop_s=SQUARE_BEAM_PADDING_PER_LOOP_S,
        assumptions="Intended intensity envelopes and archived pi-time strengths; mean light shifts ideally compensated. The compensation uses beam 0. Archive/LUT calibration systematics and parity-analysis pulses are excluded.",
        source_hdf5_sha256=hashlib.sha256(Path(run.file_path).read_bytes()).hexdigest())
