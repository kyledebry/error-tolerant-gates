"""Error-budget rows for spin flips from white transverse magnetic-field noise.

Each row is the pooled spin-flip rate gamma (flips out of m = +1/2 per ion, ``src.analysis.calibrations.spin_flip_rate``) times the
noise exposure T, converted with error shares from a model of the noise acting throughout the exposure:

* Uncorrected: every flip counts, 2 ions x gamma x T.
* Ideal correction and error detection: the share of 2 gamma T that remains after the spin-cat Jz/Jz^2 recovery or
  after ideal detection, from ``src.analysis.error_channels.spin_flip_model`` (Lindblad operators Jx and Jy at rate
  kappa = gamma / 8.5, two Jz^2 loops with the RF pi echo between them, the compensation pulse, and the code state
  before and after the gate), evaluated segment by segment over the timing of the sequence. Inside the loops the
  twisting turns most of the noise into errors that leave the code space; in the echo gap and the idle time the Jx
  part is a logical phase error. The central value is a field common to both ions; noise independent per ion sets
  the other end, combined with the rate uncertainty in quadrature (common-versus-independent taken as uniform
  between the two).

The SSB row (``ssb_row``) uses the same model at the operating point of the 69 SSB blocks (RIDs 147781-155626),
exposure-weighted over the blocks: noise during two loops of the blocks' loop time, the echo gap between them (gate
duration minus two loops minus compensation) and the Jz^2 compensation, no idle time; T is the mean inserted-gate
duration.
"""
import math

import numpy as np

from src.data.disk_cache import disk_cached
from src.analysis.error_channels.spin_flip_model import bell_error_shares, bell_timing, error_shares
from src.simulation.ssb_replay import CHI

BELL_STORAGE_S = bell_timing()["storage"]  # Bell sequence: end of encoding to start of decoding


def bell_shares():
    """{stage: (common field, independent noise per ion)} for the Bell sequence."""
    shares = bell_error_shares()
    return {stage: (shares["common"][stage], shares["independent"][stage])
            for stage in ("error_corrected", "error_detected")}


def spin_flip_errors(gamma, gamma_err, exposure_s, sequence):
    """{stage: (value, low, high)} for raw and the stages of ``sequence``.

    ``sequence`` is "bell" (shares from the Bell-sequence model) or a dict {stage: (common, independent)} of shares
    of 2 gamma T."""
    shares = bell_shares() if sequence == "bell" else sequence
    raw_conv = 2 * exposure_s
    out = {"raw": (raw_conv * gamma, raw_conv * max(0.0, gamma - gamma_err), raw_conv * (gamma + gamma_err))}
    for stage, (common, independent) in shares.items():
        value = raw_conv * gamma * common
        sd = value * math.hypot(gamma_err / gamma, (common - independent) / math.sqrt(12) / common)
        out[stage] = (value, max(0.0, value - sd), value + sd)
    return out


def ssb_timing():
    """Exposure-weighted loop time, compensation time and inserted-gate duration (s) of the 69 SSB blocks, and the
    echo gap between the loops."""
    from src.analysis.benchmarking.ssb_blocks import operating_calibrations

    op = operating_calibrations()["operating"]
    w = np.array([o["exposure"] for o in op], float)
    w /= w.sum()
    loop, comp, gate = (float(w @ np.array([o[k] for o in op])) for k in ("loop_s", "compensation_s", "gate_duration_s"))
    return dict(loop=loop, compensation=comp, gate=gate, echo_gap=gate - 2 * loop - comp)


def ssb_segments(timing=None):
    """Loop, echo gap (half before and half after the echo), loop, compensation."""
    t = timing or ssb_timing()
    return (("loop", t["loop"], CHI), ("static", t["echo_gap"] / 2), ("echo", 0.0), ("static", t["echo_gap"] / 2),
            ("loop", t["loop"], CHI), ("compensation", t["compensation"], -2 * CHI))


@disk_cached()
def ssb_error_shares(timing):
    """{"common"|"independent": {raw, error_corrected, error_detected}} first-order shares of 2 gamma T over the SSB
    gate segments of ``timing``."""
    segments = ssb_segments(timing)
    return {name: error_shares(segments, collective) for name, collective in (("common", True), ("independent", False))}


def ssb_row(fit=None):
    """Transverse-field (spin-flip) row of the SSB budget: raw and detected (value, low, high) per inserted gate from
    the pooled flip rate ``fit`` (``spin_flip_rate.spin_flip_fit()``) over the mean inserted-gate duration."""
    if fit is None:
        from src.analysis.calibrations.spin_flip_rate import spin_flip_fit
        fit = spin_flip_fit()
    timing = ssb_timing()
    shares = ssb_error_shares(timing)
    common, independent = shares["common"]["error_detected"], shares["independent"]["error_detected"]
    errs = spin_flip_errors(fit["gamma"], fit["gamma_total_error"], timing["gate"],
                            {"error_detected": (common, independent)})

    def stage(name):
        value, low, high = errs[name]
        return dict(value=value, low=low, high=high, kind="calibrated_model")
    rids = fit["rids"]
    return dict(
        key="transverse_field", label="Transverse field\nnoise (spin flips)", group="undetectable",
        raw=stage("raw"), detected=stage("error_detected"),
        basis=(f"{fit['model_description']} gamma = {fit['gamma']:.7f} +/- {fit['gamma_total_error']:.7f} /s per ion; "
               f"chi2 = {fit['chi2']:.2f} for {fit['dof']} degrees of freedom, statistical error scaled by "
               f"sqrt(chi2/dof). Raw: 2 ions x {timing['gate'] * 1e3:.4f} ms x gamma (mean inserted-gate duration). "
               f"Detected: {common * 100:.1f} % of 2 gamma T remains undetected (gate-channel model with noise during "
               f"the two {timing['loop'] * 1e6:.2f} us loops, the {timing['echo_gap'] * 1e6:.1f} us echo gap and the "
               f"{timing['compensation'] * 1e6:.2f} us compensation, common field); {independent * 100:.1f} % for "
               "independent noise per ion sets the other end, combined with the rate uncertainty in quadrature. "
               "Assumes white noise near the Zeeman frequency."),
        source=(f"Joint fit of three three-round SpinFlipT1 measurements (17-18 November), RIDs {min(rids)}-{max(rids)} "
                "(twelve runs); gate timing of the 69 SSB blocks"))
