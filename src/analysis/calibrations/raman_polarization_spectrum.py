"""Periodically driven D5/2 Raman spectra without an internal-transition RWA.

Uses the complete D5/2 -> P3/2 dipole matrices, including the beat-note vector and tensor light shifts.
The carrier-only model drops terms needed for half-frequency resonances.
Motion, scattering, and technical noise are not included here.
"""
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.optimize import brentq, root

from src.analysis.calibrations.polarization import clebsch_gordan

M = np.arange(-2.5, 3.0)
POLARIZATIONS = (
    {1: -(1 - 1j) / 2, -1: (1 + 1j) / 2},
    {1: -(1 + 1j) / 2, -1: (1 - 1j) / 2},
)
DIPOLES = {}
for q in (-1, 0, 1):
    DIPOLES[q] = np.array([
        [clebsch_gordan(2.5, m, 1, q, 1.5, e) / 2 if np.isclose(e, m + q) else 0
         for m in M] for e in np.arange(-1.5, 2.0)
    ])


def archived_light_shifts(path) -> np.ndarray:
    """Signed kappa_b/(2*pi) in Hz from each beam's archived Jz2 pi time."""
    with h5py.File(path) as handle:
        times = np.array([float(handle[f"archive/lines.raman{b}.pi_time"][()]) for b in (0, 1)])
    if np.any(times <= 0):
        raise ValueError("Archived Raman pi times must be positive")
    return -1 / (4 * times)


def optical_terms(zeeman_hz, kappa_hz, cross_hz, vertical_field_ratio=0.0):
    """H(t)/h = H0 + V exp(i*2*pi*f*t) + V† exp(-i*2*pi*f*t).

    Horizontal beams are orthogonal, as in S2. Equal, real vertical field
    components are assumed, matching the manuscript's polarization bound.
    The horizontal reference amplitudes stay fixed when adding this small
    impurity. kappa and cross_hz describe those horizontal components.
    """
    beams = [sum(p[q] * DIPOLES[q] for q in (-1, 1))
             + vertical_field_ratio * DIPOLES[0] for p in POLARIZATIONS]
    h0 = np.diag(zeeman_hz * (M - M[0])).astype(complex)
    for kappa, beam in zip(kappa_hz, beams):
        h0 += 120 * kappa * (beam.conj().T @ beam)
    h0 -= np.eye(6) * h0[0, 0]
    return h0, -120 * cross_hz * (beams[0].conj().T @ beams[1])


def floquet_hamiltonian(beat_hz, h0, drive, order=6):
    """Sambe matrix with Fourier harmonics -order,...,+order; entries in Hz."""
    size = 6 * (2 * order + 1)
    h = np.zeros((size, size), dtype=complex)
    for n in range(-order, order + 1):
        i = (n + order) * 6
        h[i:i + 6, i:i + 6] = h0 + np.eye(6) * n * beat_hz
        if n < order:
            h[i:i + 6, i + 6:i + 12] = drive.conj().T
            h[i + 6:i + 12, i:i + 6] = drive
    return h


def _flop_gap(beat_hz, h0, drive, order=6):
    values, vectors = np.linalg.eigh(floquet_hamiltonian(beat_hz, h0, drive, order))
    dominant = np.argsort(abs(vectors[6 * order])**2)[-2:]
    return float(abs(np.diff(values[dominant])[0]))


@dataclass
class RamanOpticalCalibration:
    zeeman_hz: float
    nominal_kappa_hz: np.ndarray
    power_scale: float
    vertical_field_ratio: float

    @property
    def kappa_hz(self):
        return self.nominal_kappa_hz * self.power_scale

    @property
    def cross_hz(self):
        return float(np.sqrt(np.prod(self.kappa_hz)))

    def terms(self, *, impurity=True):
        return optical_terms(self.zeeman_hz, self.kappa_hz, self.cross_hz,
                             self.vertical_field_ratio if impurity else 0.0)

    def to_dict(self):
        return dict(zeeman_hz=float(self.zeeman_hz), nominal_kappa_hz=self.nominal_kappa_hz.tolist(),
                    power_scale=float(self.power_scale), kappa_hz=self.kappa_hz.tolist(),
                    cross_hz=self.cross_hz, vertical_field_ratio=float(self.vertical_field_ratio),
                    vertical_power_ratio=float(self.vertical_field_ratio**2),
                    power_scale_source="Common intensity transfer from archived Jz2 calibration to measured strong Rabi flop",
                    polarization_assumption="Equal real vertical field components in the two beams")


def calibrate_optical_spectrum(nominal_kappa_hz, weak_center_hz, strong_probe_hz,
                               strong_rabi_hz, weak_probe_hz, weak_rabi_hz):
    """Transfer archived light shifts to the Rabi runs, without fitting a secondary dip.

    The archive sets the beam-power ratio. One common power factor is fixed
    by the strong Rabi frequency (b), and the vertical field by the weak Rabi
    frequency (d). The principal weak carrier's center sets the Zeeman
    reference. Neither the location nor depth of the second dip is fitted.
    """
    nominal = np.asarray(nominal_kappa_hz, dtype=float)
    def residual(parameters):
        fz, scale = parameters[0] * 1e6, parameters[1]
        kappa = nominal * scale
        h0, drive = optical_terms(fz, kappa, np.sqrt(np.prod(kappa)))
        values, vectors = np.linalg.eigh(floquet_hamiltonian(weak_center_hz, h0, drive))
        # Diabatic weak carrier: |-5/2,n=0> and |-3/2,n=-1>.
        initial = np.argmax(abs(vectors[36])**2)
        target = np.argmax(abs(vectors[31])**2)
        return [(values[target] - values[initial]) / 1e3,
                (_flop_gap(strong_probe_hz, h0, drive) - strong_rabi_hz) / 1e3]
    solved = root(residual, [(weak_center_hz + 4 * nominal.sum()) / 1e6, 1.0])
    if not solved.success or max(abs(np.asarray(residual(solved.x)))) > 1e-5 or solved.x[1] <= 0:
        raise ValueError(f"Raman calibration did not converge: {solved.message}")
    result = RamanOpticalCalibration(solved.x[0] * 1e6, nominal, solved.x[1], 0.0)
    # Estimate a bracket from the linear-in-pi-field edge matrix element.
    _, probe_drive = optical_terms(result.zeeman_hz, result.kappa_hz, result.cross_hz, 1e-4)
    estimate = weak_rabi_hz / (2 * abs(probe_drive[0, 1]) / 1e-4)
    def mismatch(ratio):
        h0, drive = optical_terms(result.zeeman_hz, result.kappa_hz, result.cross_hz, ratio)
        return _flop_gap(weak_probe_hz, h0, drive) - weak_rabi_hz
    result.vertical_field_ratio = float(brentq(mismatch, estimate / 4, estimate * 4))
    return result


def optical_survival(beat_hz, pulse_time_s, calibration, *, order=6, phase=0.0, return_norm=False):
    """Predict a fixed-time spectrum retaining all beat-note harmonics.

    Reconstructs the physical spin amplitude by summing the Fourier sectors;
    it does not trace them out or renormalize the answer to conceal truncation.
    """
    h0, drive = calibration.terms()
    frequencies = np.atleast_1d(beat_hz)
    probabilities, norms = [], []
    harmonics = np.arange(-order, order + 1)
    for frequency in frequencies:
        values, vectors = np.linalg.eigh(floquet_hamiltonian(frequency, h0, drive, order))
        state = (vectors * np.exp(-2j * np.pi * values * pulse_time_s)) @ vectors[6 * order].conj()
        sectors = state.reshape(2 * order + 1, 6)
        spin = np.sum(sectors * np.exp(1j * harmonics * (2 * np.pi * frequency * pulse_time_s + phase))[:, None], axis=0)
        probabilities.append(abs(spin[0])**2)
        norms.append(float(np.sum(abs(spin)**2)))
    probabilities, norms = np.asarray(probabilities), np.asarray(norms)
    return (probabilities, norms) if return_norm else probabilities
