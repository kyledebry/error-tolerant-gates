"""SSB error-budget rows from the Raman, scattering, spin-echo and lifetime calibrations, at the SSB operating point.

Operating point: the 69 ``GateHistoricalFixedSSB`` blocks RIDs 147781-155626 (``src.analysis.benchmarking.ssb_blocks``), each
weighted by its inserted-gate exposure (inserted gates times attempted trials over its counted points). The rows use
the exposure-weighted mean beam areas a_b (J_z^2 area of each Raman beam per gate, compensation included in beam 0)
and the exposure-weighted mean inserted-gate duration T.

Rows (``rows()``; raw and detected gate error with one-standard-deviation range):
  raman_intensity     shot-to-shot Gaussian spread sigma_b of each beam's Rabi rate (one-ion single-beam Rabi decay,
                      RIDs 146191-146212, ``src.analysis.calibrations.raman_intensity_noise.raman_rabi_split``), independent between
                      the beams and common to both ions, through the light shift and the geometric force together;
  raman_illumination  static fractional half-difference delta_b of the two ions' Rabi rates in each beam (two-ion
                      decay, RIDs 146168-146183, one-ion sigma held); which ion is brighter in each beam is not known,
                      so the value is the mean of "same ion brighter in both beams" and "opposite ions", the range runs
                      from the lower opposite-ion to the upper same-ion case;
  scattering_loss     Raman scattering out of D5/2, 2/3 (a_0 + a_1) kappa / (chi_0 + chi_1), with the loss rate per
                      unit coupling of the 13 and 18 Nov scattering scans
                      (``src.analysis.calibrations.raman_scattering_sublevels.scattering_constant``);
  spin_dephasing      white Jz noise at the inverse-variance mean of the spin-echo rates of RIDs 123873 and 145979
                      (``src.analysis.calibrations.d52_jz2_quadrupole.fit_spin_echo_pooled``) over T
                      (``src.analysis.error_budget.bell_channels.spin_dephasing_errors``);
  d52_decay           natural decay of either ion out of D5/2 during T, 1 - exp(-2 T / tau), with the lifetime of RID
                      106701 (``src.analysis.calibrations.d52_lifetime.d52_lifetime``).
"""
from __future__ import annotations

import numpy as np

from src.data.disk_cache import disk_cached

FIGURE_ID = "supplement.ssb_error_budget_table"
SPIN_ECHO_RIDS = (123873, 145979)
GROUP = "code_detected"
KIND = "calibrated_model"


def _stage(values):
    """Value (first entry) with the range spanned by all entries."""
    return dict(value=float(values[0]), low=float(min(values)), high=float(max(values)), kind=KIND)


def _zero():
    return dict(value=0.0, low=None, high=None, kind=KIND)


def operating_point() -> dict:
    """Exposure-weighted mean beam areas (rad) and inserted-gate duration (s) of the 69 SSB blocks."""
    from src.analysis.benchmarking.ssb_blocks import operating_calibrations

    op = operating_calibrations()["operating"]
    w = np.array([o["exposure"] for o in op], float)
    w /= w.sum()
    return dict(blocks=len(op), mean_beam_areas_rad=(w @ np.array([o["areas_rad"] for o in op])).tolist(),
                mean_gate_duration_s=float(w @ np.array([o["gate_duration_s"] for o in op])))


def raman_gate_error(areas_rad, sigma=(0.0, 0.0), delta=(0.0, 0.0), order=24) -> dict:
    """Raw and detected error of one SSB gate on the spin-cat Bell target with Raman intensity errors.

    Beam b's fractional intensity on ion 1 is 1 + x_b + delta_b, on ion 2 1 + x_b - delta_b, with x_b a Gaussian
    shot-to-shot fluctuation of width sigma_b (independent between the beams, ``order``-point Gauss-Hermite
    quadrature). Light shift exp(-i sum_b a_b (x_b +- delta_b) z_i^2) on each ion (the mean shift is compensated) and
    geometric phase (pi/2)[(g_1 z_1 + g_2 z_2)^2 - (z_1 + z_2)^2] with the force on ion i scaling as
    g_i = sqrt((1 + x_0 +- delta_0)(1 + x_1 +- delta_1))."""
    from src.simulation.spin_cat_code import analyze_spin_cat_purification, spin_cat_bell_target

    a0, a1 = areas_rad
    d0, d1 = delta
    z = np.linspace(2.5, -2.5, 6)
    z1, z2 = np.repeat(z, 6), np.tile(z, 6)
    nodes, wt = np.polynomial.hermite.hermgauss(order)
    x = (np.sqrt(2) * sigma[0] * nodes[:, None] + 0 * nodes[None, :]).ravel()
    y = (np.sqrt(2) * sigma[1] * nodes[None, :] + 0 * nodes[:, None]).ravel()
    weights = (np.outer(wt, wt) / np.pi).ravel()
    phase = np.zeros((36, len(x)))
    for sign, zi in ((1, z1), (-1, z2)):
        phase += (a0 * (x + sign * d0) + a1 * (y + sign * d1))[None, :] * (zi ** 2)[:, None]
    g1 = np.sqrt((1 + x + d0) * (1 + y + d1))
    g2 = np.sqrt((1 + x - d0) * (1 + y - d1))
    phase += (np.pi / 2) * ((g1[None, :] * z1[:, None] + g2[None, :] * z2[:, None]) ** 2 - (z1 + z2)[:, None] ** 2)
    target = spin_cat_bell_target()
    m = analyze_spin_cat_purification(target[:, None] * np.exp(-1j * phase) * np.sqrt(weights), target)
    return dict(raw=float(m["infidelity"]), detected=float(m["postselected_infidelity"]))


def spin_echo_rate(figure_id=FIGURE_ID) -> dict:
    """Inverse-variance mean of the white-noise spin-echo rates of RIDs 123873 (4 Nov) and 145979 (18 Nov)."""
    from src.analysis.calibrations.d52_jz2_quadrupole import fit_spin_echo_pooled

    fits = {rid: fit_spin_echo_pooled(rid, figure_id=figure_id) for rid in SPIN_ECHO_RIDS}
    g = np.array([f.gamma_s_inv for f in fits.values()])
    dg = np.array([f.gamma_err_s_inv for f in fits.values()])
    iw = dg ** -2.0
    return dict(fits={rid: dict(gamma_s_inv=float(f.gamma_s_inv), gamma_err_s_inv=float(f.gamma_err_s_inv))
                      for rid, f in fits.items()},
                gamma_s_inv=float(iw @ g / iw.sum()), gamma_err_s_inv=float(iw.sum() ** -0.5))


def raman_rows(split, areas) -> dict:
    s = [split[b]["one_ion"]["gaussian"]["sigma"] for b in ("Raman0", "Raman1")]
    se = [split[b]["one_ion"]["gaussian"]["sigma_err"] for b in ("Raman0", "Raman1")]
    d = [split[b]["two_ion"]["delta_with_one_ion_sigma"]["delta"] for b in ("Raman0", "Raman1")]
    de = [split[b]["two_ion"]["delta_with_one_ion_sigma"]["delta_err_total"] for b in ("Raman0", "Raman1")]
    temporal = [raman_gate_error(areas, sigma=(s[0] + k * se[0], s[1] + k * se[1])) for k in (0, -1, 1)]
    same = [raman_gate_error(areas, delta=(d[0] + k * de[0], d[1] + k * de[1])) for k in (0, -1, 1)]
    opposite = [raman_gate_error(areas, delta=(d[0] + k * de[0], -(d[1] + k * de[1]))) for k in (0, -1, 1)]
    a = f"{areas[0]:.2f} and {areas[1]:.2f} rad"
    intensity = dict(
        key="raman_intensity", label="Raman intensity noise", group=GROUP,
        raw=_stage([t["raw"] for t in temporal]), detected=_stage([t["detected"] for t in temporal]),
        basis=("Shot-to-shot fractional spread of each beam's Rabi rate from the one-ion single-beam Jz^2 Rabi decay to "
               f"150 pi: {s[0] * 100:.3f} +- {se[0] * 100:.3f} % and {s[1] * 100:.3f} +- {se[1] * 100:.3f} % (errors scaled "
               "by sqrt(chi2/dof); the fits are poor, chi2/dof about 5). Independent Gaussian fluctuations of the two "
               "beams, common to both ions; joint local Jz^2 and geometric-force error at the mean beam areas "
               f"{a}. A non-Gaussian tail is not included."),
        source=("One-ion RamanRabiND scans, RIDs 146191-146212 (18-19 November); exposure-weighted beam areas of the "
                "69 SSB blocks"))

    def illumination(name):
        return dict(value=(same[0][name] + opposite[0][name]) / 2, low=min(x[name] for x in opposite),
                    high=max(x[name] for x in same), kind=KIND)
    illum = dict(
        key="raman_illumination", label="Unequal illumination", group=GROUP,
        raw=illumination("raw"), detected=illumination("detected"),
        basis=("Static fractional half-difference of the two ions' Rabi rates in each beam, from the two-ion decay "
               f"with the one-ion width held: {d[0] * 100:.3f} +- {de[0] * 100:.3f} % and {d[1] * 100:.3f} +- "
               f"{de[1] * 100:.3f} % (Raman1 from two of four subsets). The sign between the beams is unknown: the "
               "range runs from opposite ions brighter (lower end) to the same ion brighter in both beams (upper "
               f"end), the value is their mean. Light shift and force at the mean beam areas {a}."),
        source=("Two-ion RamanRabiND scans RIDs 146168-146183 (18 November) with the one-ion scans; exposure-weighted "
                "beam areas of the 69 SSB blocks"))
    return dict(raman_intensity=intensity, raman_illumination=illum)


def scattering_row(constant, areas) -> dict:
    loss = 2 / 3 * float(np.sum(areas)) * constant["ratio"]
    rel = constant["ratio_error"] / constant["ratio"]
    return dict(
        key="scattering_loss", label="Raman loss to\nother manifolds", group=GROUP,
        raw=dict(value=loss, low=loss * (1 - rel), high=loss * (1 + rel), kind=KIND), detected=_zero(),
        basis=("Bright loss out of D5/2 per gate for two ions in the binomial code: 2/3 (a_0 + a_1) kappa / (chi_0 + "
               "chi_1), where 2/3 is two ions times the code average of 1/4 + m^2/15, a_b the exposure-weighted beam "
               f"areas ({areas[0]:.2f} and {areas[1]:.2f} rad, compensation included) and kappa / (chi_0 + chi_1) = "
               f"{constant['ratio'] * 1e5:.3f} +- {constant['ratio_error'] * 1e5:.3f} x 1e-5 per rad the measured "
               "scattering constant over the beams' summed Jz^2 coupling, natural decay subtracted."),
        source=("Six-sublevel scattering scans of 13 November (RIDs 136521-136571, m = -5/2 scan cut at its ion loss) "
                "and 18 November (RIDs 145871-145976), each normalised by its own beam pi times, combined by inverse "
                "variance; beam areas of the 69 SSB blocks"))


def dephasing_row(echo, duration_s) -> dict:
    from src.analysis.error_budget.bell_channels import spin_dephasing_errors

    g, dg = echo["gamma_s_inv"], echo["gamma_err_s_inv"]
    errs = [spin_dephasing_errors(x, duration_s) for x in (g, max(0.0, g - dg), g + dg)]
    f = echo["fits"]
    return dict(
        key="spin_dephasing", label="Spin dephasing", group=GROUP,
        raw=_stage([e["raw"] for e in errs]), detected=_stage([e["error_detected"] for e in errs]),
        basis=(f"White-noise spin-echo dephasing rate {g:.3f} +- {dg:.3f} /s (inverse-variance mean of "
               f"{f[123873]['gamma_s_inv']:.3f} +- {f[123873]['gamma_err_s_inv']:.3f} /s and {f[145979]['gamma_s_inv']:.3f} "
               f"+- {f[145979]['gamma_err_s_inv']:.3f} /s), independent on the two ions, over the mean inserted-gate "
               f"duration {duration_s * 1e6:.1f} us."),
        source=("Spin-echo calibrations RID 123873 (4 November) and RID 145979 (18 November); gate durations of the "
                "69 SSB blocks"))


def decay_row(lifetime, duration_s) -> dict:
    tau, dtau = lifetime.tau, lifetime.tau_err
    decay = [float(-np.expm1(-2 * duration_s / t)) for t in (tau, tau + dtau, tau - dtau)]
    return dict(
        key="d52_decay", label="$D_{5/2}$ decay", group=GROUP, raw=_stage(decay), detected=_zero(),
        basis=("Natural decay of either ion out of D5/2 during the mean inserted-gate duration "
               f"{duration_s * 1e6:.1f} us, 1 - exp(-2 T / tau); preparation, checks and readout do not depend on the "
               "number of inserted gates and are not charged per gate."),
        source=f"D5/2 lifetime {tau:.3f}({dtau * 1e3:.0f}) s (RID 106701); gate durations of the 69 SSB blocks")


@disk_cached()
def rows() -> dict:
    """The five rows, keyed by row key, each with key, label, group, raw, detected, basis and source."""
    from src.analysis.calibrations.d52_lifetime import d52_lifetime
    from src.analysis.calibrations.raman_intensity_noise import raman_rabi_split
    from src.analysis.calibrations.raman_scattering_sublevels import scattering_constant

    point = operating_point()
    areas, duration = point["mean_beam_areas_rad"], point["mean_gate_duration_s"]
    out = raman_rows(raman_rabi_split(FIGURE_ID), areas)
    out["scattering_loss"] = scattering_row(scattering_constant(FIGURE_ID), areas)
    out["spin_dephasing"] = dephasing_row(spin_echo_rate(FIGURE_ID), duration)
    out["d52_decay"] = decay_row(d52_lifetime(FIGURE_ID), duration)
    return out
