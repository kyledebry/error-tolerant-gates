"""Simulation and analysis of internal state transitions driven by sigma+/- Raman beams.

Models thermal single-ion Raman detuning/time scans on the 40Ca+ D_5/2 manifold.
Exact eigendecomposition of the time-independent optical-elimination / Raman
rotating-wave Hamiltonian, retaining all motional orders without sideband RWA.
For pure sigma+/sigma- polarization, the six-level D_5/2 manifold splits into two
decoupled three-level parity blocks:
  - Block A: |-5/2>, |-1/2>, |+3/2> (populated for initial state |-5/2>, RID 109114)
  - Block B: |-3/2>, |+1/2>, |+5/2> (populated for initial state |+1/2>, RID 109119)
"""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from config.motional import COM_FREQUENCY_HZ
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

DEFAULT_RID_M52 = 109114
DEFAULT_RID_P12 = 109119
DEFAULT_RID = DEFAULT_RID_M52

# Physical constants for 40Ca+
FZ = 6.823e6  # Zeeman splitting (Hz)
FTRAP = COM_FREQUENCY_HZ  # Axial COM trap frequency (Hz)
TMIN = np.array([6.1e-6, 5.33e-6])  # Single-beam pi-time minimums (s)
MASS = 39.9625909 * 1.66053906660e-27  # kg
HBAR = 1.054571817e-34  # J*s
WAVELENGTH = 859e-9  # m
K_RAMAN = np.sqrt(2.0) * 2.0 * np.pi / WAVELENGTH
ETA = K_RAMAN * np.sqrt(HBAR / (2.0 * MASS * 2.0 * np.pi * FTRAP))
DEFAULT_NBAR = 3.0


def displacement_real(eta: float, nmax: int) -> np.ndarray:
    """Exact projected displacement operator in a real diagonal Fock-phase gauge.

    D = exp[i eta(a+a†)] becomes real exp[eta(a†-a)] under |n> -> i^n|n>.
    Laguerre recurrence avoids exponentiating a truncated oscillator operator.
    """
    size = nmax + 1
    d = np.zeros((size, size))
    x = eta * eta
    for k in range(size):
        lag_prev = 0.0
        lag = 1.0
        for n in range(size - k):
            if n:
                lag_next = ((2 * n - 1 + k - x) * lag - (n - 1 + k) * lag_prev) / n
                lag_prev, lag = lag, lag_next
            pref = math.exp(
                -x / 2.0
                + k * math.log(eta)
                + (math.lgamma(n + 1) - math.lgamma(n + k + 1)) / 2.0
            )
            val = pref * lag
            d[n + k, n] = val
            d[n, n + k] = ((-1) ** k) * val
    return d


class RamanInternalTransitionsModel:
    """Optical elimination / Raman rotating-wave Hamiltonian model for D_5/2 internal transitions."""

    def __init__(
        self,
        initial_m: float = -2.5,
        nmax: int = 40,
        coupling_scale: float = 1.0,
        nbar: float = DEFAULT_NBAR,
        fz: float = FZ,
        ftrap: float = FTRAP,
        tmin: np.ndarray = TMIN,
    ):
        self.initial_m = float(initial_m)
        self.nmax = nmax
        self.size = nmax + 1
        self.dim = 3 * self.size

        if np.isclose(self.initial_m, -2.5):
            self.m = np.array([-2.5, -0.5, 1.5])
            self.init_idx = 0
            self.m_ref = -2.5
        elif np.isclose(self.initial_m, 0.5):
            self.m = np.array([-1.5, 0.5, 2.5])
            self.init_idx = 1
            self.m_ref = 0.5
        else:
            raise ValueError(f"Unsupported initial_m: {initial_m}. Supported values are -2.5 or 0.5.")

        self.fz = fz
        self.ftrap = ftrap
        self.tmin = np.asarray(tmin)
        self.kappa_individual = -1.0 / (4.0 * self.tmin)
        self.kappa = float(self.kappa_individual.sum())
        self.cross = -np.sqrt(np.prod(self.kappa_individual)) / 2.0 * coupling_scale
        self.nbar = nbar

        d = displacement_real(ETA, nmax)
        self.base = np.zeros((self.dim, self.dim))
        for i, m_val in enumerate(self.m[:-1]):
            clebsch = np.sqrt(
                (2.5 - m_val) * (2.5 + m_val + 1) * (2.5 - m_val - 1) * (2.5 + m_val + 2)
            )
            left = slice((i + 1) * self.size, (i + 2) * self.size)
            right = slice(i * self.size, (i + 1) * self.size)
            self.base[left, right] = self.cross * clebsch * d
            self.base[right, left] = self.base[left, right].T

        self.weights = (nbar / (1.0 + nbar)) ** np.arange(self.size) / (1.0 + nbar)
        self.tail = float(1.0 - self.weights.sum())
        self.weights /= self.weights.sum()

        self.number = np.tile(np.arange(self.size), 3)
        self.spin = np.repeat(self.m - self.m_ref, self.size)
        self.tensor = np.repeat(self.m**2 - self.m_ref**2, self.size)

    def hamiltonian(self, beat_hz: float) -> np.ndarray:
        """Construct the Hamiltonian matrix in Hz for a given Raman beat frequency."""
        h = self.base.copy()
        diag = (
            (self.fz - beat_hz / 2.0) * self.spin
            + self.kappa * self.tensor
            + self.ftrap * self.number
        )
        h[np.diag_indices_from(h)] = diag
        return h

    def probabilities(self, beat_hz: float, times_s: np.ndarray) -> np.ndarray:
        """Compute survival probability in initial state at beat_hz for an array of times."""
        vals, vecs = np.linalg.eigh(self.hamiltonian(beat_hz))
        start_idx = self.init_idx * self.size
        w = vecs[start_idx : start_idx + self.size, :]
        projector = w.T @ w
        density = w.T @ (self.weights[:, None] * w)
        kernel = projector * density.T
        phase = np.exp(-2j * np.pi * vals[:, None] * times_s[None, :])
        p = np.sum(phase * (kernel @ phase.conj()), axis=0).real
        return np.clip(p, 0.0, 1.0)

    def compute_scan(
        self, beats_hz: np.ndarray, times_s: np.ndarray
    ) -> np.ndarray:
        """Evaluate survival probabilities across a 2D grid of beats and times.

        Returns array of shape (len(beats_hz), len(times_s)).
        """
        return np.array([self.probabilities(f, times_s) for f in beats_hz])


@dataclass
class RamanScanData:
    """Experimental Raman detuning/time 2D scan dataset (RID 109114 or 109119)."""

    rid: int
    initial_m: float  # -2.5 (-5/2) or +0.5 (+1/2)
    detuning_hz: np.ndarray  # 1D unique detunings (Hz), shape (M,)
    pulse_time_s: np.ndarray  # 1D unique pulse times (s), shape (N,)
    p_survival: np.ndarray  # 2D array, shape (len(pulse_time_s), len(detuning_hz))

    @property
    def detuning_mhz(self) -> np.ndarray:
        return self.detuning_hz / 1e6

    @property
    def pulse_time_us(self) -> np.ndarray:
        return self.pulse_time_s * 1e6


def load_raman_scan_data(
    rid: int = DEFAULT_RID,
    figure_id: Optional[str] = None,
) -> RamanScanData:
    """Load and grid Raman detuning vs pulse time experimental scan (RID 109114 or 109119).

    Parameters:
        rid: Run ID (109114 for initial m = -5/2, 109119 for initial m = +1/2).
        figure_id: Optional figure identifier for provenance tracking.

    Returns:
        RamanScanData containing sorted 1D axes and 2D probability matrix.
    """
    exp: NDScanRun = load_experiment(rid, figure_id=figure_id)
    raw_time = exp.axes["motional_cat.MotionalCatState.pulse_time"]
    raw_det = exp.axes["motional_cat.MotionalCatState.detuning"]
    raw_p = exp.channels["P_avg"]

    # Determine initial state
    transition = exp.params.get("motional_cat.MotionalCatState.transition", "")
    if transition == "P12" or rid == DEFAULT_RID_P12:
        initial_m = 0.5
    else:
        initial_m = -2.5

    u_time = np.sort(np.unique(raw_time))
    u_det = np.sort(np.unique(raw_det))

    grid = np.zeros((len(u_time), len(u_det)), dtype=float)
    for t_val, d_val, p_val in zip(raw_time, raw_det, raw_p):
        ti = int(np.argmin(np.abs(u_time - t_val)))
        di = int(np.argmin(np.abs(u_det - d_val)))
        grid[ti, di] = p_val

    grid = np.clip(grid, 0.0, 1.0)
    return RamanScanData(
        rid=rid,
        initial_m=initial_m,
        detuning_hz=u_det,
        pulse_time_s=u_time,
        p_survival=grid,
    )
