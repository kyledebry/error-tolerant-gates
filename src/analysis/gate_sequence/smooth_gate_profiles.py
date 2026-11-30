"""Smooth-gate waveforms from Hughes et al., arXiv:2510.17286, Sec. II.3.

Times and angular detunings use compatible units. Detunings are positive
magnitudes; choose the physical drive-sideband sign separately.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SmoothGateProfile:
    """Sin² amplitude edges and the paper's Eq. (18)-(19) detuning ramp."""

    tau_g: float = 0.12
    tau_d: float = 0.38
    tau_c: float = 0.0
    omega_max: float = 1.0
    delta_max: float = 1.0
    delta_min: float = 0.18
    j: float = 3.0

    def __post_init__(self):
        if self.tau_g <= 0 or self.tau_d <= 0 or self.tau_c < 0:
            raise ValueError("tau_g and tau_d must be positive; tau_c must be nonnegative")
        if self.omega_max < 0 or not 0 < self.delta_min < self.delta_max or self.j <= 0:
            raise ValueError("require omega_max >= 0, 0 < delta_min < delta_max, j > 0")

    @property
    def duration(self):
        return 2 * (self.tau_g + self.tau_d) + self.tau_c

    def _time(self, t):
        time = np.asarray(t, dtype=float)
        if np.any(~np.isfinite(time)) or np.any((time < 0) | (time > self.duration)):
            raise ValueError("times must be finite and inside the gate")
        return time

    def amplitude(self, t):
        """Rabi-frequency amplitude: sin² on/off, constant plateau."""
        time = self._time(t)
        edge = np.clip(np.minimum(time, self.duration - time) / self.tau_g, 0, 1)
        return self.omega_max * np.sin(np.pi * edge / 2) ** 2

    def detuning(self, t):
        """Detuning magnitude, with mirrored ramps and optional center hold.

        Eq. (18)'s printed b is dimensionally inconsistent; b must be
        delta_max**(-j) to satisfy the stated endpoints. This implementation
        uses those endpoints directly.
        """
        time = self._time(t)
        s = np.clip(np.minimum(time - self.tau_g,
                               self.duration - self.tau_g - time) / self.tau_d, 0, 1)
        smooth = s - np.sin(2 * np.pi * s) / (2 * np.pi)
        inverse_power = self.delta_max ** (-self.j) + smooth * (
            self.delta_min ** (-self.j) - self.delta_max ** (-self.j))
        return inverse_power ** (-1 / self.j)

    def phase(self, t, *, carrier_angular_frequency=0.0, samples=4097):
        """Integral of carrier + detuning, in radians, from gate start to t."""
        time = self._time(t)
        if samples < 2:
            raise ValueError("samples must be at least 2")
        grid = np.linspace(0, self.duration, samples)
        delta = self.detuning(grid)
        integral = np.r_[0.0, np.cumsum((delta[1:] + delta[:-1]) * np.diff(grid) / 2)]
        return carrier_angular_frequency * time + np.interp(time, grid, integral)
