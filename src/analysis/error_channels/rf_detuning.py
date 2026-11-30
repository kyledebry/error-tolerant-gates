"""Global RF detuning SPAM inferred from the two-ion Ramsey splitting.

Finite six-level rotations are propagated through preparation, echo, decoding and the
spin-cat parity analyzer. The allocation forwards the state through the Bell estimator
(populations plus fitted parity contrast), as for the 729-nm readout SPAM. The two ions
see opposite detunings +/-Delta_f/2 about a carrier centred between their resonances,
with Delta_f from the two-ion Ramsey fit of RID 109002.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from src.analysis.error_channels.d52_returns import gate_trajectory
from src.analysis.gate_sequence.simulation_timing import gate_timing
from src.analysis.benchmarking.parity import fit_parity_scan
from src.simulation.spin_cat_code import spin_matrices

PI_TIME_S = gate_timing()["rf_pi_calibration_s"]


def rf_rotation(angle, phase_rad, detuning_hz, *, pi_time_s=PI_TIME_S):
    """exp[-it(Omega J_phi + 2*pi*delta_f Jz)], Omega=pi/t_pi.

    A negative angle changes drive phase, while detuning retains its sign.
    t_pi is full spin inversion, not an individual adjacent-level Rabi time.
    """
    if not np.isfinite([angle, phase_rad, detuning_hz, pi_time_s]).all() or pi_time_s <= 0:
        raise ValueError('Require finite RF parameters and a positive inversion time')
    x, y, z = spin_matrices()
    if angle < 0:
        angle = -angle
        phase_rad += np.pi
    h = np.pi/pi_time_s*(np.cos(phase_rad)*x+np.sin(phase_rad)*y)+2*np.pi*detuning_hz*z
    return expm(-1j*h*angle*pi_time_s/np.pi)


def rf_recovery_operators():
    """Phase-fixed I,Jz,Jz² recovery for the experimentally prepared Jy cats."""
    code = rf_rotation(np.pi/2, 0., 0.)[:, [5, 0]]
    _, _, z = spin_matrices()
    syndromes = (code, z@code/np.sqrt(1.25), (z@z-1.25*np.eye(6))@code/np.sqrt(2.5))
    return tuple(code @ e.conj().T for e in syndromes)


def gate_output(detunings_hz, case, *, corrected=False, n_cutoff=12, include_tensor=True):
    """RF state preparation and echo on the exact linear-force half propagator."""
    detunings = np.asarray(detunings_hz, float)
    if detunings.shape != (2,) or not np.isfinite(detunings).all():
        raise ValueError('Require two finite RF detunings')
    trajectory = gate_trajectory(case)
    alpha = trajectory['alpha'][-1]
    area = trajectory['area'][-1]
    m = np.linspace(2.5, -2.5, 6)
    M = np.repeat(m, 6)+np.tile(m, 6)
    Q = np.repeat(m*m, 6)+np.tile(m*m, 6)
    tensor = sum(case['gate_areas_rad'])/2 if include_tensor else 0.
    a = np.diag(np.sqrt(np.arange(1, n_cutoff)), 1).astype(complex)
    motion = {s: expm(s*(alpha*a.conj().T-alpha.conjugate()*a)) for s in range(-5, 6)}

    def pulse(angle, phase):
        return np.kron(*[rf_rotation(angle, phase, f) for f in detunings])

    def half(amplitudes):
        return np.stack([np.exp(1j*(area*s*s+tensor*Q[i]))*(motion[int(s)]@amplitudes[i])
                         for i, s in enumerate(M)])
    amplitudes = np.zeros((36, n_cutoff), complex)
    amplitudes[35, 0] = 1.
    amplitudes = pulse(np.pi/2, 0.)@amplitudes
    amplitudes = half(amplitudes)
    amplitudes = pulse(np.pi, 0.)@amplitudes
    amplitudes = half(amplitudes)
    # One fixed ideal calibration of the deterministic tensor rotation.
    # Its phase during the imperfect echo has already been retained.
    amplitudes *= np.exp(-2j*tensor*Q)[:, None]
    recovery_trace = float(np.linalg.norm(amplitudes)**2)
    if corrected:
        kraus = rf_recovery_operators()
        amplitudes = np.concatenate([np.kron(a, b)@amplitudes for a in kraus for b in kraus], axis=1)
        recovery_trace = float(np.linalg.norm(amplitudes)**2)
    amplitudes = pulse(np.pi/2, np.pi)@amplitudes
    return amplitudes, recovery_trace


def parity_response(amplitudes, detunings_hz, phases_turns):
    """Bell-estimator errors; readout flags are applied after the parity analyzer, as in the sequence."""
    rho = amplitudes@amplitudes.conj().T
    readout = np.ones(6)
    readout[5] = -1
    parity = np.kron(readout, readout)
    accepted = np.zeros(36)
    accepted[[0, 5, 30, 35]] = 1
    diag = rho.diagonal().real
    pacc = float(accepted@diag)
    even = float((1+parity@diag)/2)
    even_accepted = float((1+(parity*accepted)@diag/pacc)/2)
    m = np.linspace(2.5, -2.5, 6)
    twisting = np.diag(np.exp(-.5j*np.pi*m*m))
    raw, detected = [], []
    for phase in phases_turns:
        # analysis_phase/(2*Delta_m)+0.5, with Delta_m=5.
        phi = 2*np.pi*(phase/10+.5)
        single = [rf_rotation(np.pi/2, phi, f)@twisting@rf_rotation(np.pi/2, phi+np.pi/2, f)
                  for f in detunings_hz]
        output = np.kron(*single)@amplitudes
        probabilities = np.sum(abs(output)**2, axis=1)
        fraction = float(accepted@probabilities)
        raw.append(float(parity@probabilities))
        detected.append(float((parity*accepted)@probabilities/fraction))
    phases = np.array(phases_turns)
    raw_fit = fit_parity_scan(phases, np.array(raw), in_radians=False)
    detected_fit = fit_parity_scan(phases, np.array(detected), in_radians=False, fix_frequency=True)
    # A Fourier fit to a distorted fringe can exceed the physical contrast by tiny
    # amounts; impose 0<=contrast<=1 when converting to a Bell-fidelity estimate.
    contrast = float(np.clip(raw_fit.amplitude, 0, 1))
    detcontrast = float(np.clip(detected_fit.amplitude, 0, 1))
    return dict(raw=float(np.clip(1-(even+contrast)/2, 0, 1)),
                error_detected=float(np.clip(1-(even_accepted+detcontrast)/2, 0, 1)))


def rf_case(detunings_hz, case, phases_turns, *, n_cutoff=12, include_tensor=True) -> dict:
    """Raw, ideal-recovery and detected Bell-estimator errors for the two ions' RF detunings."""
    output, _ = gate_output(detunings_hz, case, n_cutoff=n_cutoff, include_tensor=include_tensor)
    corrected, _ = gate_output(detunings_hz, case, corrected=True, n_cutoff=n_cutoff, include_tensor=include_tensor)
    response = parity_response(output, detunings_hz, phases_turns)
    corrected_response = parity_response(corrected, detunings_hz, phases_turns)
    return dict(raw=response['raw'], error_corrected=corrected_response['raw'],
                error_detected=response['error_detected'])
