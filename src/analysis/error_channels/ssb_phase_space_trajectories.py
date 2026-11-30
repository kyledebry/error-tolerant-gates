"""Single-loop phase-space trajectories at the waveform and force of the SSB motion budget.

Ground-state mean trajectories <a>(t) for each M = -5..5 compare all Lamb-Dicke orders with first order, at the
same force amplitude, for one loop at the operating point of the 69 SSB blocks (``src.analysis.error_channels.ssb_motion``:
exposure-weighted loop time and COM frequency, model force calibration). The budget itself propagates the
measured thermal mixture through both loops; these illustrative traces are not that error.
"""
import numpy as np
from scipy.integrate import solve_ivp

from src.data.disk_cache import disk_cached
from src.analysis.error_channels import ssb_motion as model


@disk_cached()
def _trajectories(loop_s, mode_frequency_hz, ramp_fraction, min_det, max_det, rabi):
    omega = 2 * np.pi * mode_frequency_hz * 1e-6
    eta = model.ld_param(2 * np.pi * mode_frequency_hz)
    T = loop_s * 1e6
    shape = model.Shape(T, ramp_fraction, min_det, max_det)
    n = model.N_FOCK
    levels = np.arange(n)
    ms = np.arange(-5, 6)
    a = np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)
    de, do = model.displacement_parts(n, eta)
    times = np.unique(np.r_[np.linspace(0, T, 3001), np.arange(0, 6, .01), T - np.arange(0, 8, .01)])
    traces = {}
    for order, even, odd in [('exact', de, do), ('ld1', np.zeros_like(de), 1j * eta * (a + a.T))]:
        def rhs(t, y):
            u = y.reshape(n, 11)
            z = shape.amp(t) * rabi / 2 * np.exp(-1j * (np.pi / 2 + omega * t + shape.ph(t)))
            p = np.exp(1j * levels * omega * t)
            v = p.conj()[:, None] * u
            return (-1j * ms[None, :] * p[:, None] * (2 * z.real * (even @ v) + 2j * z.imag * (odd @ v))).ravel()
        initial = np.zeros((n, 11), complex)
        initial[0, :] = 1
        sol = solve_ivp(rhs, (0, T), initial.ravel(), t_eval=times, method='DOP853',
                        rtol=1e-10, atol=1e-10, max_step=np.pi / (4 * omega))
        if not sol.success:
            raise RuntimeError(sol.message)
        u = sol.y.reshape(n, 11, -1)
        if np.max(abs(np.sum(abs(u) ** 2, axis=0) - 1)) > 1e-6:
            raise RuntimeError('SSB trajectory propagation lost normalization')
        alpha = np.sum(np.sqrt(np.arange(1, n))[:, None, None] * u[:-1].conj() * u[1:], axis=0)
        alpha *= np.exp(-2j * np.pi * 1.75 * times / T)[None, :]
        traces[order] = {int(m): dict(t=times * 1e-6, x=np.sqrt(2) * alpha[i].real,
                                      p=np.sqrt(2) * alpha[i].imag) for i, m in enumerate(ms)}
    return traces


def ssb_waveform_trajectories():
    """{'exact' | 'ld1': {M: {'t' (s), 'x', 'p'}}} for one loop at the operating point."""
    g = model.gate_parameters()
    return _trajectories(g['loop_s'], g['mode_frequency_hz'], g['ramp_fraction'], g['min_det'], g['max_det'],
                         g['rabi_rad_per_us'])
