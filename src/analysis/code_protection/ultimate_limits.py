"""Exact six-level spin-cat channels and their ideal protection limits.

The target is (|00> - i|11>)/sqrt(2), the closed pi/2 collective gate's
Bell phase convention. It is sensitive to X_A, X_B and X_A X_B errors.
Heating is exp(i theta S), theta Gaussian. Force noise is quasistatic
fractional force delta, Gaussian, with the EXACT closed-loop area change
 epsilon = (pi/2) [(1+delta)^2-1], and unitary exp(i epsilon S^2).
No closure error, recovery-operation error or optimized recovery is included.

For binomial weights w_k=binom(5,k)/32, normalized Krawtchouk polynomials
P_a form the complete local diagonal-error basis. P_5 flips the codewords,
and P_(5-a)=P_5 P_a. The fixed conventional recovery corrects a=0,1,2;
its failure probability is the positive weight outside that local square.
Detection accepts the four corners a,b in {0,5}: it detects all nonconstant
local polynomials through degree four. Mixtures are pooled BEFORE dividing
by acceptance. Positive amplitude norms avoid subtraction of near-unit
fidelities; exactly integer polynomial moments remove structural zeros.
"""
from functools import lru_cache
from math import comb, factorial

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm

TREATMENTS = ("raw", "error_corrected", "error_detected")
FAMILIES = ("heating", "force_amplitude")


@lru_cache(maxsize=1)
def _expansion():
    """Integer moments enforce vanishing low-degree errors exactly."""
    binomial = [comb(5, k) for k in range(6)]
    polynomials = [[sum((-1)**j * comb(k, j) * comb(5-k, a-j)
                        for j in range(max(0, a-5+k), min(k, a)+1))
                    for k in range(6)] for a in range(6)]
    normalization = np.sqrt(np.outer(binomial, binomial)).ravel()
    transform = np.array([[binomial[k]*binomial[l]*polynomials[a][k]*polynomials[b][l]
                           for k in range(6) for l in range(6)]
                          for a in range(6) for b in range(6)], dtype=float)
    transform /= 1024 * normalization[:, None]
    generators = np.array([5-k-l for k in range(6) for l in range(6)])
    series = {}
    for power in (1, 2):
        values = [int(x)**power for x in generators]
        coefficients = []
        for n in range(65):
            moments = [sum(binomial[k]*binomial[l]*polynomials[a][k]*polynomials[b][l]
                           * values[6*k+l]**n for k in range(6) for l in range(6))
                       for a in range(6) for b in range(6)]
            coefficients.append(np.array([float(v / (1024*factorial(n))) for v in moments])
                                / normalization)
        series[power] = np.array(coefficients)
    return transform, generators, series


def polynomial_amplitudes(phases, power=1):
    """Exact unitary expansion, with stable Taylor evaluation near zero."""
    if power not in (1, 2):
        raise ValueError("Generator power must be one or two")
    phases = np.atleast_1d(np.asarray(phases, float))
    transform, collective, series = _expansion()
    result = np.einsum("nm,km->nk",
                       np.exp(1j*phases[:, None]*collective[None, :]**power),
                       transform, optimize=False)
    small = np.abs(phases) <= .1
    if np.any(small):
        # Horner evaluation includes exact-zero coefficients, without cancelling
        # the leading constant against numerical projection residuals.
        z = 1j*phases[small, None]
        amplitude = np.zeros((small.sum(), 36), complex)
        for coefficient in series[power][::-1]:
            amplitude = amplitude*z + coefficient
        result[small] = amplitude
    return result.reshape(-1, 6, 6)


@lru_cache(maxsize=4096)
def noise_metrics(sigma, family="heating", *, quadrature=96):
    """Bell infidelity and acceptance for a Gaussian physical noise width.

    Heating sigma is the rms collective phase (rad); force sigma is the rms
    fractional FORCE amplitude, not intensity or geometric area. Raw and QEC
    retain every shot. Detection normalizes a pooled accepted density matrix.
    """
    if family not in FAMILIES or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Require a known family and a nonnegative finite width")
    nodes, weights = roots_hermitenorm(quadrature)
    weights = weights / np.sqrt(2*np.pi)
    fluctuation = sigma*nodes
    phases = fluctuation if family == "heating" else (np.pi/2)*fluctuation*(2+fluctuation)
    c = polynomial_amplitudes(phases, 1 if family == "heating" else 2)
    q = np.einsum("n,nab->ab", weights, abs(c)**2)
    mask = np.ones((6, 6), bool)
    mask[0, 0] = False
    raw = q[mask].sum()
    correctable = np.zeros((6, 6), bool)
    correctable[:3, :3] = True
    corners = np.zeros((6, 6), bool)
    corners[np.ix_([0, 5], [0, 5])] = True
    accepted_error = q[0, 5]+q[5, 0]+q[5, 5]
    acceptance = q[corners].sum()
    rejection = q[~corners].sum()
    return dict(raw=float(raw), error_corrected=float(q[~correctable].sum()),
                error_detected=float(accepted_error/acceptance),
                acceptance_probability=float(np.clip(acceptance, 0, 1)),
                rejection_probability=float(np.clip(rejection, 0, 1)),
                unflagged_probability=float(accepted_error),
                normalization=float(q.sum()), sigma=float(sigma), family=family)


@lru_cache(maxsize=8)
def noise_curves(points=81, minimum=1e-6, maximum=.1, quadrature=96):
    """Compare families at equal isolated raw Bell infidelity p."""
    x = np.geomspace(minimum, maximum, points)
    output = {"x": x, "metric": "Bell-state infidelity", "families": {}}
    for family in FAMILIES:
        records = []
        for p in x:
            sigma = brentq(lambda s: noise_metrics(s, family, quadrature=quadrature)["raw"]-p,
                           0, .5, xtol=1e-15)
            records.append(noise_metrics(sigma, family, quadrature=quadrature))
        output["families"][family] = {
            key: np.array([record[key] for record in records])
            for key in (*TREATMENTS, "sigma", "acceptance_probability",
                        "rejection_probability", "unflagged_probability")}
    return output


def work_noise_estimates():
    """Heating allocation and isolated force noise at the SSB operating point.

    The local Raman Jz² error is not the force-amplitude contribution. Use the
    separately recorded fractional force noise from the beam-intensity fits.
    """
    from src.analysis.calibrations.raman_beam_noise import ssb_raman_calibration
    from src.analysis.error_budget.ssb_motion_rows import rows as motion_rows

    heating = next(row["raw"] for row in motion_rows() if row["key"] == "motion_heating")
    raw = heating["value"]
    heating_sigma = brentq(lambda s: noise_metrics(s, "heating")["raw"] - raw, 0, .5)
    force = ssb_raman_calibration()
    sigma, error = force["relative_force_std"], force["relative_force_std_err"]
    nominal = noise_metrics(sigma, "force_amplitude")
    lower = noise_metrics(max(0., sigma - error), "force_amplitude")["raw"]
    upper = noise_metrics(sigma + error, "force_amplitude")["raw"]
    return dict(
        heating=dict(estimate=(raw, heating["low"], heating["high"]),
                     metrics=noise_metrics(heating_sigma, "heating"),
                     source="SSB motion_heating allocation"),
        force_amplitude=dict(estimate=(nominal["raw"], lower, upper), metrics=nominal,
                             relative_force_std=sigma, relative_force_std_err=error,
                             source="SSB single-ion Raman Rabi widths; force noise only"),
    )
