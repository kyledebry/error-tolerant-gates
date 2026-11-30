"""Applied smooth-gate waveform of a LogicalQubitGate-family run, rebuilt from its archived settings.

Mirrors ``SmoothPulse.smooth_pulse_sequence``/``prep_dma_sequence`` and
``MTDDSPhaserFragment.play_sequence_mu`` (ARTIQ NDScan): 100 ns sample holds,
frequency written half a step after the amplitude, saved inverse Jz² LUT, 15-bit amplitude
words. The beam-0 tone is double-passed, so the applied beat is volt.frequency_measured - δ(t).
FTW quantization is not modeled.
"""

from __future__ import annotations

import h5py
import numpy as np

from src.analysis.gate_sequence.pulse_timeline import (
    DMA_STEP, _command_amplitude, dma_sample_starts, smooth_gate_fraction,
)

ASF_FULL_SCALE = 32767
FREQUENCY_LAG_S = DMA_STEP / 2


def _detuning_hz(times, pulse_time, ramp_frac, min_det, max_det):
    """Programmed |δ|/(2π) in Hz; det units are 2π/(flat time) as in ``SmoothPulse``."""
    t_flat = pulse_time * (1 - 2 * ramp_frac)
    tau_g, tau_d = pulse_time * ramp_frac, t_flat / 2
    nominal = 1 / t_flat
    low, high = min_det * nominal, max_det * nominal
    t = np.clip(times - tau_g, 0, t_flat)
    t = np.where(t <= tau_d, t, 2 * tau_d - t)
    shape = t / 2 - tau_d / (4 * np.pi) * np.sin(2 * np.pi * t / tau_d)
    sweep = (1 / high**3 + (2 / tau_d) * (1 / low**3 - 1 / high**3) * shape) ** (-1 / 3)
    inside = (times >= tau_g) & (times < tau_g + t_flat)
    return np.where(inside, sweep, high)


def applied_waveform(run) -> dict:
    """Piecewise-constant applied amplitude and detuning of ``run`` (times in µs)."""
    prefix = next(k[:-len("pulse_shape")] for k in run.params if k.endswith(".pulse_shape"))
    if run.params[prefix + "pulse_shape"] != "OxSmooth":
        raise ValueError("Only the OxSmooth DMA waveform is reconstructed")
    pulse_time, ramp_frac, min_det, max_det = (
        float(run.params[prefix + name]) for name in ("pulse_time", "ramp_frac", "min_det", "max_det"))
    with h5py.File(run.file_path, "r") as f:
        archive = f["archive"]
        lut_amp = np.asarray(archive["lines.raman0.interpolations.jz2_amp.amp"][()], dtype=float)
        lut_fraction = np.asarray(archive["lines.raman0.interpolations.jz2_amp.rabi_fraction"][()], dtype=float)
        com_frequency_hz = float(archive["volt.frequency_measured"][()])
        full_amplitude = float(archive["lines.raman0.amplitude"][()])

    times, fraction = smooth_gate_fraction(pulse_time, ramp_frac)
    asf = np.round(_command_amplitude(fraction, lut_amp, lut_fraction) * ASF_FULL_SCALE)
    starts, duration = dma_sample_starts(asf, round(full_amplitude * ASF_FULL_SCALE))
    order = np.argsort(lut_amp)
    forward = np.maximum.accumulate(np.clip(lut_fraction[order], 0, 1))
    delivered = np.interp(asf / ASF_FULL_SCALE, lut_amp[order], forward)
    detuning = _detuning_hz(times, pulse_time, ramp_frac, min_det, max_det)
    active = asf > 0
    return dict(
        run_rid=int(run.rid), pulse_time=pulse_time, ramp_frac=ramp_frac, min_det=min_det, max_det=max_det,
        com_frequency_hz=com_frequency_hz,
        amplitude_start_us=starts / 1e-6, amplitude=np.sqrt(delivered),
        detuning_start_us=(starts + FREQUENCY_LAG_S) / 1e-6, detuning_hz=detuning,
        duration_us=duration / 1e-6, min_applied_detuning_hz=float(detuning[active].min()),
        max_applied_detuning_hz=float(detuning[active].max()),
    )
