"""Fitting and analysis of J_z^2 correction angle vs. erasure fraction in logical qubit gates.

Fits erasure fraction vs. J_z^2 correction angle data from a two-ion logical-qubit gate
experiment (trapped-ion spin-5/2 qudits, ARTIQ/ndscan "LogicalQubitGate", logical_gate=True,
detect_erasures=True, scanning jz2_corr_angle).

PHYSICS:
Per ion, the sequence is:
  1. Start in |m = -5/2> along z.
  2. R_x(pi/2) rotation.
  3. J_z^2 phase exp(-i * a * J_z^2), where a = pi * (x - x0) and x0 is the angle at which
     the J_z^2 correction cancels the gate's residual single-ion light shift.
  4. R_x(-pi/2) rotation.

Treating spin-5/2 as 5 symmetric spin-1/2 gives the probability that an ion stays in the
qubit pair {m = -5/2, m = +5/2}:
  P(d) = |10 + 5*exp(-2i*a) + exp(-6i*a)|^2 / 256
       = [126 + 100*cos(2*pi*d) + 10*cos(4*pi*d) + 20*cos(6*pi*d)] / 256, with d = x - x0.
  P(0) = 1 and P(0.5) = 1/16.

MODEL:
1. Two ions, both seeing the same J_z^2 error, each independently in the pair with probability P.
   Erasure is flagged if at least one ion is out of the pair, so the non-erased probability is P^2:
     E_ideal(d) = 1 - P(d)^2.
2. Decoherence: the centre is shifted by Gaussian random amount eps ~ N(0, sigma^2), in turns,
   common to both ions and varying shot to shot. Averaging P^2 over eps gives:
     <P^2>_sigma(d) = D_0 + 2 * sum_{n=1..6} D_n * exp(-2*pi^2*n^2*sigma^2) * cos(2*pi*n*d)
   where D_n are the cosine-series coefficients of P^2 obtained from convolving the Fourier
   coefficients of P(d).
3. Constant background erasure bg in [0, 1) for SPAM and other leakage:
     E(x) = 1 - (1 - bg) * <P^2>_sigma(x - x0).
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
from scipy.optimize import curve_fit

from src.data.pooling import binomial_error, pool_counts
from src.data.ndscan_parser import NDScanRun

# Fourier coefficients of P(d):
# P(d) = c_0 + 2 * sum_{n=1..3} c_n cos(2*pi*n*d)
# c = [c_-3, c_-2, c_-1, c_0, c_1, c_2, c_3]
_C_COEFFS = np.array([10.0, 5.0, 50.0, 126.0, 50.0, 5.0, 10.0], dtype=float) / 256.0
_D_FULL = np.convolve(_C_COEFFS, _C_COEFFS)
# Indices 6..12 correspond to n = 0..6
D_COEFFS = _D_FULL[6:]
_HARMONICS = np.arange(1, 7, dtype=float)


def p2_sigma(d: Union[float, np.ndarray], sigma: float) -> np.ndarray:
    """Evaluate shot-averaged <P^2>_sigma(d) under Gaussian center fluctuations eps ~ N(0, sigma^2).

    Parameters:
        d: Displacement angle d = x - x0 in turns.
        sigma: Standard deviation of shot-to-shot angle noise in turns.

    Returns:
        Averaged non-erased probability <P^2>_sigma(d).
    """
    d_arr = np.asarray(d, dtype=float)
    d_mesh = d_arr[..., np.newaxis]
    damp = np.exp(-2.0 * (np.pi ** 2) * (_HARMONICS ** 2) * (sigma ** 2))
    harmonics = np.cos(2.0 * np.pi * _HARMONICS * d_mesh)
    return D_COEFFS[0] + 2.0 * np.sum(D_COEFFS[1:] * damp * harmonics, axis=-1)


def jz2_erasure_model(
    x: Union[float, np.ndarray],
    x0: float,
    sigma: float,
    bg: float,
) -> np.ndarray:
    """Evaluate two-ion erasure fraction model E(x) clamped to [0, 1].

    Parameters:
        x: J_z^2 correction angle in turns.
        x0: Optimal correction angle canceling residual light shift in turns.
        sigma: Angle fluctuation width in turns.
        bg: Constant background leakage / SPAM erasure in [0, 1).

    Returns:
        Predicted erasure fraction E(x).
    """
    x_arr = np.asarray(x, dtype=float)
    val = 1.0 - (1.0 - bg) * p2_sigma(x_arr - x0, sigma)
    return np.clip(val, 0.0, 1.0)


@dataclass
class Jz2ErasureFitResult:
    """Container for J_z^2 correction angle vs. erasure fraction fit results."""

    x0: float
    x0_err: float
    sigma: float
    sigma_err: float
    bg: float
    bg_err: float
    e_min: float
    e_min_err: float
    reduced_chi2: float
    chi2: float
    dof: int
    pcov: Optional[np.ndarray] = None
    pcov_rescaled: Optional[np.ndarray] = None

    def eval(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluate fit model at angle(s) x in turns."""
        return jz2_erasure_model(x, self.x0, self.sigma, self.bg)

    def eval_with_uncertainty(
        self,
        x: Union[float, np.ndarray],
        step: float = 1e-5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate fit model and propagated 1-sigma uncertainty using the parameter covariance."""
        x_arr = np.asarray(x, dtype=float)
        y_fit = self.eval(x_arr)
        cov = self.pcov_rescaled if self.pcov_rescaled is not None else self.pcov
        if cov is None:
            return y_fit, np.zeros_like(y_fit)

        # Numerical Jacobian with respect to (x0, sigma, bg)
        y_x0 = jz2_erasure_model(x_arr, self.x0 + step, self.sigma, self.bg)
        y_sig = jz2_erasure_model(x_arr, self.x0, self.sigma + step, self.bg)
        y_bg = jz2_erasure_model(x_arr, self.x0, self.sigma, self.bg + step)

        j_x0 = (y_x0 - y_fit) / step
        j_sig = (y_sig - y_fit) / step
        j_bg = (y_bg - y_fit) / step

        J = np.stack([j_x0, j_sig, j_bg], axis=-1)  # shape (..., 3)
        var = np.sum((J @ cov) * J, axis=-1)
        y_err = np.sqrt(np.maximum(0.0, var))
        return y_fit, y_err

    def get_dense_curve(
        self,
        num_points: int = 400,
        x_range: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate smooth (x, y, y_err) coordinates for plotting."""
        if x_range is None:
            x_min, x_max = 0.0, 1.0
        else:
            x_min, x_max = x_range
        x_dense = np.linspace(x_min, x_max, num_points)
        y_dense, y_err_dense = self.eval_with_uncertainty(x_dense)
        return x_dense, y_dense, y_err_dense


def fit_jz2_erasure(
    x: np.ndarray,
    y: np.ndarray,
    y_err: Optional[np.ndarray] = None,
    error_floor: float = 0.01,
    p0: Optional[Tuple[float, float, float]] = None,
) -> Jz2ErasureFitResult:
    """Fit two-ion J_z^2 erasure data with multi-start optimization and covariance rescaling.

    Parameters:
        x: Array of J_z^2 correction angles in turns.
        y: Array of erasure fractions in [0, 1].
        y_err: Optional array of 1-sigma binomial errors.
        error_floor: Minimum uncertainty floor (default: 0.01).
        p0: Optional single start (x0, sigma, bg) replacing the multi-start grid.

    Returns:
        Jz2ErasureFitResult containing optimal parameters and propagated uncertainties.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y_err is not None:
        y_err = np.asarray(y_err, dtype=float)
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(y_err)
        x, y, y_err = x[mask], y[mask], y_err[mask]
    else:
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        y_err = np.ones_like(y) * error_floor

    if len(x) < 4:
        raise ValueError(f"Insufficient data points for 3-parameter fit (found {len(x)}).")

    # Sort in ascending x order
    sort_idx = np.argsort(x)
    x, y, y_err = x[sort_idx], y[sort_idx], y_err[sort_idx]

    sigma_err = np.maximum(y_err, error_floor)

    min_idx = int(np.argmin(y))
    x0_data_min = float(x[min_idx])
    offsets = [0.0, 0.1, -0.1, 0.25, -0.25, 0.5]
    sigma_inits = [0.02, 0.06, 0.12]
    bg_inits = [0.05, float(np.clip(y[min_idx], 0.0, 0.9))]

    best_chi2 = np.inf
    best_popt = None
    best_pcov = None
    bounds = ([-np.inf, 0.0, 0.0], [np.inf, 0.5, 0.95])

    if p0 is None:
        starts = [[x0_data_min + off, s, b] for off in offsets for s in sigma_inits for b in bg_inits]
    else:
        starts = [list(p0)]
    for start in starts:
        try:
            popt, pcov = curve_fit(
                jz2_erasure_model,
                x,
                y,
                p0=start,
                sigma=sigma_err,
                absolute_sigma=True,
                bounds=bounds,
                maxfev=10000,
            )
            residuals = (y - jz2_erasure_model(x, *popt)) / sigma_err
            chi2 = float(np.sum(residuals ** 2))
            if chi2 < best_chi2:
                best_chi2 = chi2
                best_popt = popt
                best_pcov = pcov
        except Exception:
            pass

    if best_popt is None or best_pcov is None:
        raise RuntimeError("Failed to converge on J_z^2 erasure fit.")

    dof = len(x) - 3
    red_chi2 = best_chi2 / dof
    rescale_factor = max(1.0, red_chi2)
    best_pcov_rescaled = best_pcov * rescale_factor

    x0_fit, sigma_fit, bg_fit = best_popt

    # Wrap x0 into [x_min, x_min + 1)
    x_min_val = float(np.min(x))
    x0_wrapped = (x0_fit - x_min_val) % 1.0 + x_min_val
    x0_err = float(np.sqrt(best_pcov_rescaled[0, 0]))
    sigma_err_fit = float(np.sqrt(best_pcov_rescaled[1, 1]))
    bg_err_fit = float(np.sqrt(best_pcov_rescaled[2, 2]))

    # Minimum erasure fraction E(x0) = 1 - (1 - bg) * <P^2>_sigma(0)
    # Propagated with the 2x2 covariance block of (sigma, bg) using forward numerical derivatives (step 1e-5)
    h = 1e-5
    e_min_val = float(jz2_erasure_model(0.0, 0.0, sigma_fit, bg_fit))
    de_dsigma = (float(jz2_erasure_model(0.0, 0.0, sigma_fit + h, bg_fit)) - e_min_val) / h
    de_dbg = (float(jz2_erasure_model(0.0, 0.0, sigma_fit, bg_fit + h)) - e_min_val) / h
    grad = np.array([de_dsigma, de_dbg], dtype=float)
    cov_sub = best_pcov_rescaled[1:3, 1:3]
    e_min_err = float(np.sqrt(np.maximum(0.0, grad @ cov_sub @ grad)))

    return Jz2ErasureFitResult(
        x0=float(x0_wrapped),
        x0_err=x0_err,
        sigma=float(sigma_fit),
        sigma_err=sigma_err_fit,
        bg=float(bg_fit),
        bg_err=bg_err_fit,
        e_min=e_min_val,
        e_min_err=e_min_err,
        reduced_chi2=float(red_chi2),
        chi2=float(best_chi2),
        dof=dof,
        pcov=best_pcov,
        pcov_rescaled=best_pcov_rescaled,
    )


def fit_jz2_erasure_counts(
    x: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    p0: Optional[Tuple[float, float, float]] = None,
    n_iter: int = 4,
) -> Jz2ErasureFitResult:
    """Fit pooled erasure counts ``k`` of ``n`` shots per angle with model-based binomial weights.

    Weights taken from the observed fractions favour points that fluctuated low and bias the
    minimum erasure down. Here the first pass uses Jeffreys-regularised observed errors; each
    later pass refits with sigma_i = sqrt(E(x_i) (1 - E(x_i)) / n_i) from the previous model
    (iteratively reweighted least squares), regularised by half a count at E = 0 or 1.
    """
    x = np.asarray(x, float)
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    ok = n > 0
    x, k, n = x[ok], k[ok], n[ok]
    p = k / n
    err = binomial_error(k, n)
    fit = fit_jz2_erasure(x, p, err, error_floor=0.0, p0=p0)
    for _ in range(n_iter):
        m = np.clip(jz2_erasure_model(x, fit.x0, fit.sigma, fit.bg), 0.5 / n, 1 - 0.5 / n)
        fit = fit_jz2_erasure(x, p, np.sqrt(m * (1 - m) / n), error_floor=0.0,
                              p0=(fit.x0, fit.sigma, fit.bg))
    return fit


def analyze_jz2_erasure_experiment(
    run: NDScanRun,
    p0: Optional[Tuple[float, float, float]] = None,
) -> Jz2ErasureFitResult:
    """Fit a J_z^2 erasure scan after pooling repeated angles as counts.

    Parameters:
        run: NDScanRun with axis_0 (correction angle, turns), an Erasure channel and a
            ``*.trials`` parameter.
        p0: Optional single start (x0, sigma, bg).

    Returns:
        Jz2ErasureFitResult from ``fit_jz2_erasure_counts``.
    """
    if run.axes.get("axis_0") is None:
        raise ValueError(f"Run {run.rid} does not have axis_0")
    channel = "Erasure" if "Erasure" in run.channels else "channel_Erasure"
    if channel not in run.channels:
        raise ValueError(f"Run {run.rid} does not have an Erasure channel")
    pooled = pool_counts(run, channel)
    return fit_jz2_erasure_counts(pooled.x, pooled.k, pooled.n, p0=p0)


@dataclass
class ErasurePopulationResult:
    """Population metrics extracted from non-erased trials in a logical gate scan."""

    rid: int
    total_trials: int
    accepted_trials: int
    p00: float
    p00_err: float
    p11: float
    p11_err: float
    p_pop: float
    p_pop_err: float
    p_pop_mean: float
    p_pop_mean_err: float


def compute_population_from_non_erased(
    run: NDScanRun,
    trials_per_point: int = 100,
) -> ErasurePopulationResult:
    """Compute entangled state population portion from a gate scan averaging all non-erased trials.

    In a logical gate run scanning jz2_corr_angle at the gate duration (such as RID 107615),
    trials that do not leak outside the qubit subspace remain in the computational basis
    {|00>, |11>}. This function extracts the population in {|00>, |11>} by pooling all accepted
    (non-erased) trials as well as computing the per-point average.

    Parameters:
        run: NDScanRun object.
        trials_per_point: Number of trials per scan point (default: 100).

    Returns:
        ErasurePopulationResult.
    """
    p0 = np.asarray(run.channels.get("P_0", run.channels.get("channel_P_0")), dtype=float)
    p2 = np.asarray(run.channels.get("P_2", run.channels.get("channel_P_2")), dtype=float)
    erasure = np.asarray(run.channels.get("Erasure", run.channels.get("channel_Erasure")), dtype=float)

    if p0 is None or p2 is None or erasure is None:
        raise ValueError(f"Run {run.rid} missing required population/erasure channels")

    # Clean non-finite
    mask = np.isfinite(p0) & np.isfinite(p2) & np.isfinite(erasure)
    p0, p2, erasure = p0[mask], p2[mask], erasure[mask]

    n_acc = np.round((1.0 - erasure) * trials_per_point)
    k0 = np.round(p0 * n_acc)
    k2 = np.round(p2 * n_acc)

    tot_acc = int(np.sum(n_acc))
    tot_trials = len(p0) * trials_per_point
    tot_k0 = float(np.sum(k0))
    tot_k2 = float(np.sum(k2))

    if tot_acc > 0:
        p00_pooled = tot_k0 / tot_acc
        p11_pooled = tot_k2 / tot_acc
        p_pop_pooled = (tot_k0 + tot_k2) / tot_acc
        p_pop_err_pooled = float(np.sqrt(max(0.0, p_pop_pooled * (1.0 - p_pop_pooled) / tot_acc)))
        p00_err_pooled = float(np.sqrt(max(0.0, p00_pooled * (1.0 - p00_pooled) / tot_acc)))
        p11_err_pooled = float(np.sqrt(max(0.0, p11_pooled * (1.0 - p11_pooled) / tot_acc)))
    else:
        p00_pooled = p11_pooled = p_pop_pooled = p_pop_err_pooled = 0.0
        p00_err_pooled = p11_err_pooled = 0.0

    # Per-point average
    p_pop_points = p0 + p2
    p_pop_mean = float(np.mean(p_pop_points))
    p_pop_mean_err = (
        float(np.std(p_pop_points, ddof=1) / np.sqrt(len(p_pop_points)))
        if len(p_pop_points) > 1
        else 0.0
    )

    return ErasurePopulationResult(
        rid=run.rid,
        total_trials=tot_trials,
        accepted_trials=tot_acc,
        p00=p00_pooled,
        p00_err=p00_err_pooled,
        p11=p11_pooled,
        p11_err=p11_err_pooled,
        p_pop=p_pop_pooled,
        p_pop_err=p_pop_err_pooled,
        p_pop_mean=p_pop_mean,
        p_pop_mean_err=p_pop_mean_err,
    )
