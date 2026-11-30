"""Parity scan fitting and analysis."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.optimize import curve_fit


@dataclass
class ParityFitResult:
    """Container for parity oscillation fit results with covariance propagation."""

    amplitude: float
    amplitude_err: float
    frequency: float
    frequency_err: float
    phase_offset: float
    phase_offset_err: float
    baseline: float
    baseline_err: float
    in_radians: bool = True
    cov: Optional[np.ndarray] = None

    def eval(self, x: np.ndarray) -> np.ndarray:
        """Evaluate fit model on input array x."""
        freq_factor = 1.0 if self.in_radians else (2.0 * np.pi)
        return self.amplitude * np.cos(freq_factor * self.frequency * x + self.phase_offset) + self.baseline

    def eval_with_uncertainty(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate fit curve and 1-sigma uncertainty using the parameter covariance matrix."""
        x = np.asarray(x, dtype=float)
        y_fit = self.eval(x)
        if self.cov is None:
            return y_fit, np.zeros_like(y_fit)

        freq_factor = 1.0 if self.in_radians else (2.0 * np.pi)
        phase_arg = freq_factor * self.frequency * x + self.phase_offset

        dA = np.cos(phase_arg)
        dphi = -self.amplitude * np.sin(phase_arg)
        dC = np.ones_like(x)

        if self.cov.shape == (4, 4):
            df = -freq_factor * x * self.amplitude * np.sin(phase_arg)
            J = np.stack([dA, df, dphi, dC], axis=1)
        elif self.cov.shape == (3, 3):
            J = np.stack([dA, dphi, dC], axis=1)
        else:
            return y_fit, np.zeros_like(y_fit)

        var = np.sum((J @ self.cov) * J, axis=1)
        y_err = np.sqrt(np.maximum(0.0, var))
        return y_fit, y_err

    def get_dense_curve(
        self, num_points: int = 400, x_range: Optional[Tuple[float, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate smooth (x, y, y_err) coordinates for plotting."""
        if x_range is None:
            x_min, x_max = (0.0, 2.0 * np.pi) if self.in_radians else (0.0, 1.0)
        else:
            x_min, x_max = x_range
        x_dense = np.linspace(x_min, x_max, num_points)
        y_dense, y_err_dense = self.eval_with_uncertainty(x_dense)
        return x_dense, y_dense, y_err_dense


def fit_parity_scan(
    x: np.ndarray,
    y: np.ndarray,
    y_err: Optional[np.ndarray] = None,
    in_radians: bool = True,
    fix_frequency: bool = False,
) -> ParityFitResult:
    """Fit a sinusoidal parity oscillation."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(y_err, dtype=float) if y_err is not None else None

    if sigma is not None and (np.all(sigma <= 0) or np.any(np.isnan(sigma))):
        sigma = None

    est_amp = (np.max(y) - np.min(y)) / 2.0
    est_baseline = float(np.mean(y))

    if fix_frequency:
        def model_fixed(phi, A, phi_0, C):
            factor = 1.0 if in_radians else (2.0 * np.pi)
            return A * np.cos(factor * phi + phi_0) + C

        p0 = [est_amp, 0.0, est_baseline]
        popt, pcov = curve_fit(
            model_fixed,
            x,
            y,
            p0=p0,
            sigma=sigma,
            absolute_sigma=(sigma is not None),
            bounds=([0.0, -2 * np.pi, -1.0], [2.0, 2 * np.pi, 1.0]),
        )
        perr = np.sqrt(np.diag(pcov)) if pcov is not None else [0.0, 0.0, 0.0]
        return ParityFitResult(
            amplitude=float(popt[0]),
            amplitude_err=float(perr[0]),
            frequency=1.0,
            frequency_err=0.0,
            phase_offset=float(popt[1]),
            phase_offset_err=float(perr[1]),
            baseline=float(popt[2]),
            baseline_err=float(perr[2]),
            in_radians=in_radians,
            cov=pcov,
        )
    else:
        def model_free(phi, A, f, phi_0, C):
            factor = 1.0 if in_radians else (2.0 * np.pi)
            return A * np.cos(factor * f * phi + phi_0) + C

        p0 = [est_amp, 1.0, 0.0, est_baseline]
        popt, pcov = curve_fit(
            model_free,
            x,
            y,
            p0=p0,
            sigma=sigma,
            absolute_sigma=(sigma is not None),
            bounds=([0.0, 0.7, -2 * np.pi, -1.0], [2.0, 1.3, 2 * np.pi, 1.0]),
        )
        perr = np.sqrt(np.diag(pcov)) if pcov is not None else [0.0, 0.0, 0.0, 0.0]
        return ParityFitResult(
            amplitude=float(popt[0]),
            amplitude_err=float(perr[0]),
            frequency=float(popt[1]),
            frequency_err=float(perr[1]),
            phase_offset=float(popt[2]),
            phase_offset_err=float(perr[2]),
            baseline=float(popt[3]),
            baseline_err=float(perr[3]),
            in_radians=in_radians,
            cov=pcov,
        )
