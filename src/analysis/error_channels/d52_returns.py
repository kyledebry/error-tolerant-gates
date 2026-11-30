"""Measured-rate D5/2 return channel with coherent spin changes and COM recoil.

The optical P3/2 manifold is adiabatically eliminated. Signed CG amplitudes
are summed within each resolved Zeeman Raman frequency, never converted into
independent measurements of the initial m state. The numerical solver evolves
the resulting Lindblad equation, including its no-jump anticommutator
(Julia ``D52ReturnChannel.simulate``, ``julia/d52_return_channel.jl``). The scattering
rate is fitted to the optical bright-loss rates of RIDs 108363, 108366-108370. Results are
cached as ``results/simulations/d52_return_channel_{key}.json``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.constants import atomic_mass, c, hbar
from scipy.integrate import cumulative_simpson, cumulative_trapezoid
from scipy.linalg import expm

from config.motional import COM_FREQUENCY_HZ
from src.analysis.error_channels.d52_dipole_matrices import get_clebsch_gordan_matrices
from src.simulation.spin_cat_code import spin_cat_recovery, spin_matrices

MODEL = "cg-coherent-isotropic-recoil-com-lindblad-exact-timing"
ROOT = Path(__file__).resolve().parents[3]
JULIA_SOURCES = ("d52_return_channel.jl",)


def scattering_operators():
    """C[m,b,q,d] for m -> m+d, in descending-m simulation order.

    L_bqd = sqrt(B_D)*u_b*Pi_d[A_q† B_b]. Keeping all m amplitudes
    in the same operator preserves elastic-scattering interference.
    """
    dipoles = {q: matrix[:, ::-1] for q, matrix in get_clebsch_gordan_matrices().items()}
    polarizations = ({1: -(1-1j)/2, -1: (1+1j)/2},
                     {1: -(1+1j)/2, -1: (1-1j)/2})
    absorption = [sum(e[q]*dipoles[q] for q in (-1, 1)) for e in polarizations]
    operators = np.zeros((6, 2, 3, 5), complex)
    for beam in range(2):
        for qi, q in enumerate((-1, 0, 1)):
            matrix = dipoles[q].conj().T @ absorption[beam]
            for di, delta in enumerate(range(-2, 3)):
                for source in range(6):
                    dest = source-delta
                    if 0 <= dest < 6:
                        operators[source, beam, qi, di] = matrix[dest, source]
    return operators


def fit_scattering_scale(result):
    """GLS fit to optical bright-loss rates, with shared lifetime covariance."""
    measured = result["calibration"]
    m = np.linspace(-2.5, 2.5, 6)
    pattern = .25+m*m/15
    bright_fraction = result["branching"]["detected"]
    design = bright_fraction*pattern
    y = np.array(measured["optical_bright_rates_s_inv"])
    covariance = np.array(measured["optical_bright_covariance_s_inv_squared"])
    precision_design = np.linalg.solve(covariance, design)
    scale = float(precision_design @ y / (design @ precision_design))
    error = float(1/np.sqrt(design @ precision_design))
    residual = y-scale*design
    return dict(kappa_s_inv=scale, kappa_s_inv_err=error,
        chi2=float(residual @ np.linalg.solve(covariance, residual)), dof=5,
        m_values=m.tolist(), measured_optical_bright_rates_s_inv=y.tolist(),
        predicted_optical_bright_rates_s_inv=(scale*design).tolist(),
        definition="Gamma_bright(m) = (1-B_D)*kappa*(1/4+m²/15); natural decay subtracted",
        branching_ratio_d52=result["branching"]["d52"],
        branching_ratio_d52_err=result["branching"]["d52_uncertainty"])


def photon_geometry(detuning_hz=1.76e12):
    """Individual absorption wavevectors and isotropic D-return emission.

    Trap axis x; quantization axis z; beams (-x+y)/sqrt(2), (x+y)/sqrt(2).
    Both emission and absorption wavelengths are the detuned laser wavelength
    for D5/2 returns; Zeeman shifts change it by a negligible fraction.
    """
    wavelength = c/(c/854.209e-9-detuning_hz)
    k = 2*np.pi/wavelength
    z0 = np.sqrt(hbar/(4*39.96259085022*atomic_mass*2*np.pi*COM_FREQUENCY_HZ))
    return dict(red_detuning_hz=detuning_hz, transition_wavelength_m=854.209e-9,
        laser_wavelength_m=wavelength, photon_wavenumber_m_inv=k,
        com_frequency_hz=COM_FREQUENCY_HZ, com_single_ion_zero_point_m=z0,
        photon_eta=k*z0, absorption_axial_eta=[-k*z0/np.sqrt(2), k*z0/np.sqrt(2)],
        mean_squared_axial_kick_eta=(k*z0)**2*(.5+1/3),
        absorption_unit_vectors=[[-1/np.sqrt(2), 1/np.sqrt(2), 0],
                                 [1/np.sqrt(2), 1/np.sqrt(2), 0]],
        emission="Isotropic directions as specified; axial cos(theta) uniform on [-1,1]",
        emission_integral="<exp[-i*eta*u*(x-x')]> = sinc(eta*(x-x')/pi)",
        quantization_axis=[0, 0, 1], trap_axis=[1, 0, 0])


def gate_trajectory(case, *, samples=160001):
    """Numerical Magnus trajectory for the same full linear-LD force as heating.

    Times are in µs. Counter-rotating terms and loop-local phase reset are
    retained. One zero-scattering force calibration is held fixed for all runs.
    """
    duration = case["loop_time_s"]*1e6
    tail = case["timing"]["dma_tail_s"]*1e6
    times = np.linspace(-2., duration+tail+2., samples)
    t = np.clip(times, 0, duration)
    ramp_fraction = case["ramp_fraction"]
    ramp = ramp_fraction*duration-case["amplitude_advance_s"]*1e6
    edge_time = np.minimum(t, duration-t)
    i0 = np.where((times >= 0) & (times <= duration),
                  np.sin(np.pi/2*np.clip(edge_time/ramp, 0, 1))**2, 0.)
    intensities = np.column_stack([i0, np.ones_like(t)])
    # Experimental chirp detunings refer to the flat portion of each loop.
    tr = ramp_fraction*duration
    flat = duration-2*tr
    tau = flat/2
    te = np.clip(np.minimum(t-tr, duration-tr-t), 0, tau)
    minimum, maximum = 1.2/(1-2*ramp_fraction), 9/(1-2*ramp_fraction)
    g = te/2-tau/(4*np.pi)*np.sin(2*np.pi*te/tau)
    detuning = (maximum**-3 + 2/tau*(minimum**-3-maximum**-3)*g)**(-1/3)
    phase = cumulative_trapezoid(-2*np.pi/duration*detuning, times, initial=0)
    phase -= np.interp(0, times, phase)
    omega = 2*np.pi*COM_FREQUENCY_HZ*1e-6
    # Red-detuned AC potential, with the CG/polarization convention above.
    drive = 2j*np.sqrt(i0)*np.cos(omega*times+phase)*np.exp(1j*omega*times)
    alpha = cumulative_simpson(drive.real, x=times, initial=0) + 1j*cumulative_simpson(drive.imag, x=times, initial=0)
    area = cumulative_simpson(np.imag(alpha.conj()*drive), x=times, initial=0)
    if area[-1] <= 0:
        raise ValueError("Unexpected geometric-phase orientation")
    force = np.sqrt(np.pi/(4*area[-1]))
    alpha *= force
    area *= force**2
    integrated_intensity = np.column_stack([cumulative_simpson(intensities[:, b], x=times, initial=0) for b in range(2)])
    return dict(times=times, alpha=alpha, area=area, intensity_area=integrated_intensity,
        amplitudes=intensities, beatphase=-omega*times-phase,
        segment_edges=np.array([-2., 0., duration, duration+tail+2.]),
        force_per_us=float(force), first_loop_residual=complex(alpha[-1]),
        maximum_displacement_per_unit_M=float(abs(alpha).max()))


def density_metrics(rho, target):
    """Phase-fixed CPTP recovery and conditional detection of a density matrix."""
    from src.analysis.error_budget.bell_channels import state_errors
    metrics = state_errors(rho, target)
    return dict(raw_fidelity=1-metrics["raw"], raw_infidelity=metrics["raw"],
        error_corrected_fidelity=1-metrics["error_corrected"],
        error_corrected_infidelity=metrics["error_corrected"],
        postselected_fidelity=1-metrics["error_detected"],
        postselected_infidelity=metrics["error_detected"],
        logical_population=1-metrics["rejection_probability"],
        erasure_fraction=metrics["rejection_probability"],
        trace=float(np.trace(rho).real), minimum_eigenvalue=float(np.linalg.eigvalsh(rho).min()))


def simulate_return_channel(*, n_cutoff=28, steps_per_loop=1024, rate_scale=1.,
        recoil=True, coherent=True, rayleigh=False, samples=160001, calibration):
    from src.simulation.julia_bridge import get_julia_session
    case = calibration["cases"][calibration["primary_case"]]
    fitted = fit_scattering_scale(calibration)
    geometry = photon_geometry()
    trajectory = gate_trajectory(case, samples=samples)
    pi_times = np.array(calibration["calibration"]["pi_times_s"])
    gate_chi = np.pi/(2*np.array(case["archived_pi_times_s"]))
    rate_amplitudes = np.sqrt(2*fitted["kappa_s_inv"]*gate_chi/(np.pi/(2*pi_times)).sum())
    code, _ = spin_cat_recovery()
    initial = np.kron(code[:, 0], code[:, 0])
    m = np.linspace(2.5, -2.5, 6)
    M = np.repeat(m, 6)+np.tile(m, 6)
    target = initial*np.exp(1j*np.pi/2*M**2)
    _, jy, _ = spin_matrices()
    jl = get_julia_session("D5/2 return channel")
    if not bool(jl.seval("isdefined(Main, :D52ReturnChannel)")):
        jl.seval(f'include("{(ROOT / "julia/d52_return_channel.jl").as_posix()}")')
    keys = ("times", "alpha", "area", "intensity_area", "amplitudes", "beatphase", "segment_edges")
    output = jl.D52ReturnChannel.simulate(scattering_operators(), initial, target,
        *[trajectory[k] for k in keys], n_cutoff=n_cutoff, steps_per_loop=steps_per_loop,
        omega=2*np.pi*COM_FREQUENCY_HZ*1e-6, eta=geometry["photon_eta"],
        rate_amplitudes=rate_amplitudes, branching=fitted["branching_ratio_d52"],
        chi=gate_chi*1e-6, compensation_area=case["compensation_area_rad"],
        recoil=recoil, coherent=coherent, rayleigh=rayleigh,
        rate_scale=rate_scale, echo_matrix=expm(-1j*np.pi*jy))
    rho = np.array(output["rho_internal"])
    metrics = density_metrics(rho, target)
    return dict(metrics=metrics, return_count=float(output["return_count"]),
        maximum_top_four_population=float(output["maximum_top_four_population"]),
        tensor_area_rad=float(output["tensor_area_rad"]), rho=rho,
        n_cutoff=n_cutoff, steps_per_loop=steps_per_loop, rate_scale=rate_scale,
        recoil=recoil, coherent_beams=coherent, rayleigh_only=rayleigh,
        geometry=geometry, scattering_calibration=fitted,
        force_per_us=trajectory["force_per_us"],
        maximum_displacement_per_unit_M=trajectory["maximum_displacement_per_unit_M"])


def return_channel_study(calibration: dict, *, n_cutoff=28, steps_per_loop=1024) -> dict:
    """Return-channel simulation (``primary``) and its zero-scattering control, cached.

    Keyed by the gate case, the scattering calibration that enters the channel (rounded to
    12 significant digits), the numerical settings and the Julia sources.
    """
    from src.simulation.julia_bridge import GATE_SIMULATION_SOURCES, cached_simulation, julia_source_digest, rounded

    case = calibration["cases"][calibration["primary_case"]]
    key = rounded(dict(model=MODEL, n_cutoff=n_cutoff, steps_per_loop=steps_per_loop,
        com_frequency_hz=COM_FREQUENCY_HZ, scattering=fit_scattering_scale(calibration),
        calibration_pi_times_s=calibration["calibration"]["pi_times_s"],
        case={k: case[k] for k in ("loop_time_s", "ramp_fraction", "amplitude_advance_s",
                                   "archived_pi_times_s", "compensation_area_rad")},
        dma_tail_s=case["timing"]["dma_tail_s"],
        julia_sha256=julia_source_digest(*JULIA_SOURCES, *GATE_SIMULATION_SOURCES)))

    def compute():
        options = dict(calibration=calibration, n_cutoff=n_cutoff, steps_per_loop=steps_per_loop)
        trials = dict(primary=simulate_return_channel(**options),
                      control=simulate_return_channel(**options, rate_scale=0.))
        for trial in trials.values():
            del trial["rho"]
            metrics = trial["metrics"]
            if abs(metrics["trace"]-1) > 1e-8 or metrics["minimum_eigenvalue"] < -1e-9:
                raise ValueError("Return-scattering evolution is not a physical density matrix")
        if trials["control"]["metrics"]["raw_infidelity"] > 1e-8:
            raise ValueError("Zero-scattering control failed")
        return trials

    return cached_simulation("d52_return_channel", key, compute)


def mean_loop_returns_row(calibration: dict) -> dict:
    """Bell-budget row: absolute D5/2-return infidelities with the measured-rate uncertainty.

    The relative error combines the fitted scattering scale and the D5/2 branching ratio
    (kappa was inferred from the bright loss / (1 - B_D), so the branching uncertainty
    enters through both).
    """
    from src.analysis.error_budget.bell_channels import metric, row

    primary = return_channel_study(calibration)["primary"]
    fit = primary["scattering_calibration"]
    b = fit["branching_ratio_d52"]
    relative_error = float(np.hypot(fit["kappa_s_inv_err"]/fit["kappa_s_inv"],
                                    fit["branching_ratio_d52_err"]/(b*(1-b))))
    keys = dict(raw="raw_infidelity", error_corrected="error_corrected_infidelity",
                error_detected="postselected_infidelity")
    return row("d52_returns", "Scattering returns to $D_{5/2}$",
               {s: metric(primary["metrics"][k], primary["metrics"][k]*relative_error) for s, k in keys.items()},
               return_count=primary["return_count"], kappa_s_inv=fit["kappa_s_inv"])
