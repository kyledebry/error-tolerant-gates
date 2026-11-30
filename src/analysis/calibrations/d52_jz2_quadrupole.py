"""Analysis of background J_z^2 quadrupole shift and J_z dephasing (e.g. RID 109009).

In these experiments, the 40Ca+ ion is prepared on the D_5/2 manifold in |-5/2>_x:
  1. Optical pumping and 729 nm laser pulse prepare the state in |-5/2> along z.
  2. An RF pi/2 rotation prepares |-5/2>_x.
  3. A spin-echo Ramsey probe wait time t is applied without Raman laser beams.
     During this free precession interval, the background electric quadrupole gradient
     induces an interaction Hamiltonian:
         H = \\hbar \\chi \\hat{J}_z^2 = 3 \\hbar \\Omega \\hat{J}_z^2
     A midpoint RF pi pulse (spin echo) inverts J_z -> -J_z, cancelling linear Zeeman
     shifts while leaving the quadratic quadrupole shift J_z^2 -> (-J_z)^2 = J_z^2 intact.
  4. Ambient white-noise magnetic field fluctuations \\delta B(t) induce J_z dephasing:
         \\mathcal{L}\\rho = -\\gamma [J_z, [J_z, \\rho]]
     In the fitted convention gamma = 1/tau; the equivalent collapse operator
     is sqrt(2*gamma) J_z.
     Under white noise, each coherence \\rho_{m, n} decays as:
         exp(- \\gamma (m - n)^2 t) = exp(- (m - n)^2 \\frac{t}{T_2})
     where T_2 = \\tau is the J_z dephasing coherence time for a \\Delta m = 1 transition.
  5. An RF pi/2 rotation rotates |-5/2>_x back to |-5/2>_z for fluorescence detection.

Theoretical flopping curve:
  Expanding P(t) = \\langle -5/2_x | \\rho(t) | -5/2_x \\rangle gives:
    P(t) = y_\\infty + \\frac{A}{256} [
        (63 + 50 e^{-t/\\tau} + 12.5 e^{-9t/\\tau} + 0.5 e^{-25t/\\tau} - 126)
        + (50 e^{-t/\\tau} + 50 e^{-4t/\\tau}) \\cos(6 \\Omega t)
        + (5 e^{-t/\\tau} + 5 e^{-16t/\\tau}) \\cos(12 \\Omega t)
        + (10 e^{-4t/\\tau} + 10 e^{-9t/\\tau}) \\cos(18 \\Omega t)
    ]
  In the limit \\tau \\to \\infty (no dephasing), this reduces exactly to the standard
  J_z^2 oscillation formula:
    P(t) = y_\\infty + \\frac{A}{256} [ 100 \\cos(6 \\Omega t) + 10 \\cos(12 \\Omega t) + 20 \\cos(18 \\Omega t) ].
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.optimize import curve_fit

from src.analysis.calibrations.jz2_rabi import clopper_pearson_uncertainty
from src.data.loader import load_experiment
from src.data.ndscan_parser import NDScanRun

DEFAULT_RID = 109009


def jz2_dephasing_model(
    t: Union[float, np.ndarray],
    Omega: float,
    tau: float,
    t0: float,
    A: float,
    y_inf: float,
) -> Union[float, np.ndarray]:
    """Theoretical J_z^2 oscillation curve under white noise J_z dephasing.

    Parameters:
        t: Time in seconds.
        Omega: Fundamental J_z^2 Rabi frequency (rad/s), where chi = 3 * Omega.
        tau: J_z dephasing coherence time (s) for a Delta m = 1 transition.
        t0: Time offset (s).
        A: Contrast scaling parameter (nominally ~ 1.0).
        y_inf: Baseline offset parameter (nominally ~ 0.5).

    Returns:
        Evaluated return probability clamped to [0, 1].
    """
    t_arr = np.asarray(t, dtype=float)
    dt = np.maximum(t_arr - t0, 0.0)

    # Coherence decay terms for (Delta m)^2 = 1, 4, 9, 16, 25
    e1 = np.exp(-1.0 * dt / tau)
    e4 = np.exp(-4.0 * dt / tau)
    e9 = np.exp(-9.0 * dt / tau)
    e16 = np.exp(-16.0 * dt / tau)
    e25 = np.exp(-25.0 * dt / tau)

    # Diagonal / zero-frequency coherences decay from 126 down to 63
    base_decay = 63.0 + 50.0 * e1 + 12.5 * e9 + 0.5 * e25 - 126.0

    # Oscillating harmonics at 6 Omega, 12 Omega, 18 Omega
    osc_6 = (50.0 * e1 + 50.0 * e4) * np.cos(6.0 * Omega * dt)
    osc_12 = (5.0 * e1 + 5.0 * e16) * np.cos(12.0 * Omega * dt)
    osc_18 = (10.0 * e4 + 10.0 * e9) * np.cos(18.0 * Omega * dt)

    osc = base_decay + osc_6 + osc_12 + osc_18
    val = y_inf + (A / 256.0) * osc

    if np.isscalar(t):
        return float(np.clip(val, 0.0, 1.0))
    return np.clip(val, 0.0, 1.0)


@dataclass
class BackgroundJz2FitResult:
    """Structured results from fitting background J_z^2 quadrupole oscillations with J_z dephasing."""

    rid: int

    # Rabi frequencies and coupling constant
    Omega_rad_s: float          # Fundamental Rabi frequency Omega (rad/s)
    Omega_err_rad_s: float
    Omega_hz: float             # Omega / (2*pi) (Hz)
    Omega_err_hz: float
    chi_rad_s: float            # Quadrupole coupling chi = 3 * Omega (rad/s)
    chi_err_rad_s: float
    chi_hz: float               # chi / (2*pi) (Hz)
    chi_err_hz: float

    # Coherence times and characteristic durations
    tau_s: float                # J_z dephasing coherence time (s)
    tau_err_s: float
    tau_ms: float               # J_z dephasing coherence time (ms)
    tau_err_ms: float
    gamma_s_inv: float          # Dephasing rate gamma = 1 / tau (s^-1)
    gamma_err_s_inv: float
    pi_time_s: float            # Pi time t_pi = pi / (6 * Omega) (s)
    pi_time_err_s: float
    pi_time_ms: float           # Pi time (ms)
    pi_time_err_ms: float
    turn_time_ms: float         # 1 turn time = 2 * t_pi (ms)
    turn_time_err_ms: float

    # Contrast and nuisance parameters
    t0_s: float                 # Time offset (s)
    t0_err_s: float
    A: float                    # Contrast
    A_err: float
    y_inf: float                # Baseline offset
    y_inf_err: float

    # Fit statistics
    chi2: float
    dof: int
    chi2_red: float
    cov: Optional[np.ndarray] = None

    # Measured points
    times_s: Optional[np.ndarray] = None
    p_mean: Optional[np.ndarray] = None
    p_err: Optional[np.ndarray] = None

    def eval(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the fitted curve at specified times (in seconds)."""
        return jz2_dephasing_model(
            t=t,
            Omega=self.Omega_rad_s,
            tau=self.tau_s,
            t0=self.t0_s,
            A=self.A,
            y_inf=self.y_inf,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to JSON-serializable dictionary."""
        d = asdict(self)
        d.pop("cov", None)
        d.pop("times_s", None)
        d.pop("p_mean", None)
        d.pop("p_err", None)
        return d


def fit_background_jz2_quadrupole(
    run_or_rid: Union[int, NDScanRun] = DEFAULT_RID,
    figure_id: Optional[str] = "supplement.bell_state_budget_table",
) -> BackgroundJz2FitResult:
    """Analyze and fit background J_z^2 quadrupole oscillations with white noise J_z dephasing.

    Parameters:
        run_or_rid: ARTIQ Run ID (e.g. 109009) or pre-loaded NDScanRun.
        figure_id: Provenance identifier for data loading.

    Returns:
        BackgroundJz2FitResult containing extracted parameters and uncertainties.
    """
    if isinstance(run_or_rid, (int, np.integer)):
        rid = int(run_or_rid)
        run = load_experiment(rid, figure_id=figure_id, sort_by_axis=True)
    else:
        run = run_or_rid
        rid = run.rid

    t = np.asarray(run.axes.get("axis_0", []), dtype=float)
    y = np.asarray(run.channels.get("P_avg", []), dtype=float)

    if len(t) == 0 or len(y) == 0:
        raise ValueError(f"Run {rid} missing required axis_0 or P_avg channel")

    # Determine binomial error bars per point
    n_trials = 100
    for k in ["rf_spectroscopy.RFSpectroscopy.num_trials", "num_trials", "n_trials"]:
        if k in run.params:
            try:
                n_trials = int(round(float(run.params[k])))
                break
            except (ValueError, TypeError):
                pass

    y_err = run.channel_errors.get("P_avg")
    if y_err is None or np.all(y_err == 0):
        y_err = np.array([
            clopper_pearson_uncertainty(int(round(yi * n_trials)), n_trials)
            for yi in y
        ])
    else:
        y_err = np.asarray(y_err, dtype=float)
        # Avoid exact zeros
        y_err = np.where(y_err <= 0, 0.05, y_err)

    # Initial parameter guesses
    p0 = [17.61, 0.38, 0.0, 1.0, 0.5]
    bounds = ([5.0, 0.01, -0.05, 0.3, 0.1], [50.0, 10.0, 0.05, 1.5, 0.9])

    popt, pcov = curve_fit(
        jz2_dephasing_model,
        t,
        y,
        p0=p0,
        sigma=y_err,
        absolute_sigma=True,
        bounds=bounds,
        maxfev=10000,
    )

    return _build_result(rid, popt, pcov, t, y, y_err)


def _build_result(rid: int, popt: np.ndarray, pcov: np.ndarray, t: np.ndarray,
                  y: np.ndarray, y_err: np.ndarray) -> BackgroundJz2FitResult:
    """Derived quantities and goodness of fit for a (Omega, tau, t0, A, y_inf) fit."""
    perr = np.sqrt(np.diag(pcov))
    Omega, tau, t0, A, y_inf = popt
    Omega_err, tau_err, t0_err, A_err, y_inf_err = perr

    chi = 3.0 * Omega
    chi_err = 3.0 * Omega_err
    f_Omega = Omega / (2.0 * np.pi)
    f_Omega_err = Omega_err / (2.0 * np.pi)
    f_chi = chi / (2.0 * np.pi)
    f_chi_err = chi_err / (2.0 * np.pi)

    t_pi = np.pi / (6.0 * Omega)
    t_pi_err = (np.pi / (6.0 * Omega**2)) * Omega_err
    t_turn = 2.0 * t_pi
    t_turn_err = 2.0 * t_pi_err

    gamma = 1.0 / tau
    gamma_err = tau_err / (tau**2)

    residuals = y - jz2_dephasing_model(t, *popt)
    chi2 = float(np.sum((residuals / y_err) ** 2))
    dof = len(t) - len(popt)
    chi2_red = chi2 / max(dof, 1)

    return BackgroundJz2FitResult(
        rid=rid,
        Omega_rad_s=float(Omega),
        Omega_err_rad_s=float(Omega_err),
        Omega_hz=float(f_Omega),
        Omega_err_hz=float(f_Omega_err),
        chi_rad_s=float(chi),
        chi_err_rad_s=float(chi_err),
        chi_hz=float(f_chi),
        chi_err_hz=float(f_chi_err),
        tau_s=float(tau),
        tau_err_s=float(tau_err),
        tau_ms=float(tau * 1e3),
        tau_err_ms=float(tau_err * 1e3),
        gamma_s_inv=float(gamma),
        gamma_err_s_inv=float(gamma_err),
        pi_time_s=float(t_pi),
        pi_time_err_s=float(t_pi_err),
        pi_time_ms=float(t_pi * 1e3),
        pi_time_err_ms=float(t_pi_err * 1e3),
        turn_time_ms=float(t_turn * 1e3),
        turn_time_err_ms=float(t_turn_err * 1e3),
        t0_s=float(t0),
        t0_err_s=float(t0_err),
        A=float(A),
        A_err=float(A_err),
        y_inf=float(y_inf),
        y_inf_err=float(y_inf_err),
        chi2=chi2,
        dof=dof,
        chi2_red=chi2_red,
        cov=pcov,
        times_s=t,
        p_mean=y,
        p_err=y_err,
    )


def pool_two_ion_echo(run: NDScanRun) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool repeated spin-echo scan points; per-ion bright fraction and its 1σ error.

    For ``num_ions`` = 2 each shot gives a bright fraction X ∈ {0, 1/2, 1} (P_0, P_1, P_2);
    the ions are correlated (common field noise), so the error uses the per-shot variance
    of X from the pooled P_0/P_1/P_2 counts (half a count added to each category), not an
    independent-ion binomial. One ion reduces to the binomial case.
    Returns (times, mean bright fraction, error, shots per time).
    """
    trials = float(run.params["rf_spectroscopy.RFSpectroscopy.num_trials"])
    n_ions = int(round(float(run.params.get("rf_spectroscopy.RFSpectroscopy.num_ions", 1))))
    x = np.asarray(run.axes["axis_0"], float)
    ux = np.unique(x)
    if n_ions == 1:
        y = np.asarray(run.channels["P_avg"], float)
        k = np.array([np.round(y[x == v] * trials).sum() for v in ux])
        n = np.array([(x == v).sum() * trials for v in ux])
        p = (k + 0.5) / (n + 1.0)
        return ux, k / n, np.sqrt(p * (1 - p) / n), n
    if n_ions != 2:
        raise ValueError(f"Run {run.rid}: pooling implemented for 1 or 2 ions, got {n_ions}")
    c = {j: np.asarray(run.channels[f"P_{j}"], float) for j in range(3)}
    mean, err, shots = [], [], []
    for v in ux:
        sel = x == v
        counts = np.array([np.round(c[j][sel] * trials).sum() for j in range(3)]) + 0.5
        n = counts.sum()
        q = counts / n
        xbar = 0.5 * q[1] + q[2]
        var = 0.25 * q[1] + q[2] - xbar**2
        raw = np.array([np.round(c[j][sel] * trials).sum() for j in range(3)])
        mean.append((0.5 * raw[1] + raw[2]) / raw.sum())
        err.append(np.sqrt(var / (n - 1.5)))
        shots.append(raw.sum())
    return ux, np.array(mean), np.array(err), np.array(shots)


# Usable acquisitions (in acquisition order) for spin-echo runs that went bad part-way.
# RID 123873: from acquisition 50 (second repeat, tenth point) one ion never reads bright
# (P_2 = 0 on every later point, P_avg ~ 0.5 at t = 0), so only the first 50 are kept.
SPIN_ECHO_VALID_ACQUISITIONS = {123873: 50}


def first_acquisitions(run: NDScanRun, n: int) -> NDScanRun:
    """Copy of ``run`` keeping only its first ``n`` acquired points (unsorted run)."""
    import dataclasses

    return dataclasses.replace(
        run,
        axes={k: np.asarray(v)[:n] for k, v in run.axes.items()},
        channels={k: np.asarray(v)[:n] for k, v in run.channels.items()},
        channel_errors={k: np.asarray(v)[:n] for k, v in run.channel_errors.items()},
    )


def fit_spin_echo_pooled(
    run_or_rid: Union[int, NDScanRun],
    figure_id: Optional[str] = None,
    omega_grid: Optional[np.ndarray] = None,
) -> BackgroundJz2FitResult:
    """Fit a spin-echo Ramsey scan after pooling repeats (``pool_two_ion_echo``).

    Unlike ``fit_background_jz2_quadrupole`` (tuned to RID 109009, Omega in 5-50 rad/s),
    the J_z^2 rate is found by a coarse grid over ``omega_grid`` before the least-squares
    fit. Every harmonic of the signal is a multiple of 6 Omega, so for a uniform time step
    dt the rates Omega and 2 pi / (6 dt) - Omega fit the sampled points identically. The
    default grid therefore covers only the principal alias, Omega < pi / (6 dt);
    ``alias_chi2`` on the result lists other local minima found inside the grid.
    Runs listed in ``SPIN_ECHO_VALID_ACQUISITIONS`` are cut to their usable acquisitions.
    """
    if isinstance(run_or_rid, (int, np.integer)):
        # Acquisition order, so a part-way failure can be cut; pooling sorts by time.
        run = load_experiment(int(run_or_rid), figure_id=figure_id, sort_by_axis=False)
        if run.rid in SPIN_ECHO_VALID_ACQUISITIONS:
            run = first_acquisitions(run, SPIN_ECHO_VALID_ACQUISITIONS[run.rid])
    else:
        run = run_or_rid
    t, y, s, _ = pool_two_ion_echo(run)
    omega_max = np.pi / (6.0 * float(np.min(np.diff(t))))
    grid = np.linspace(0.2, omega_max, 1200) if omega_grid is None else np.asarray(omega_grid)
    lower = [0.0, 0.01, -0.01, 0.3, 0.1]
    upper = [float(grid.max()), 50.0, 0.01, 1.5, 0.9]
    starts = []
    for om in grid:
        best = None
        for tau in (0.1, 0.3, 1.0, 3.0):
            r = np.sum(((jz2_dephasing_model(t, om, tau, 0.0, 1.0, 0.5) - y) / s) ** 2)
            best = r if best is None or r < best else best
        starts.append(best)
    starts = np.asarray(starts)
    order = np.argsort(starts)
    fits = []
    for i in order[:12]:
        try:
            popt, pcov = curve_fit(jz2_dephasing_model, t, y, p0=[grid[i], 0.5, 0.0, 1.0, 0.5],
                                   sigma=s, absolute_sigma=True, bounds=(lower, upper), maxfev=20000)
        except RuntimeError:
            continue
        chi2 = float(np.sum(((jz2_dephasing_model(t, *popt) - y) / s) ** 2))
        fits.append((chi2, popt, pcov))
    if not fits:
        raise RuntimeError(f"Spin-echo fit failed for run {run.rid}")
    fits.sort(key=lambda f: f[0])
    chi2, popt, pcov = fits[0]
    dof = max(len(t) - len(popt), 1)
    others = [f for f in fits[1:] if abs(f[1][0] - popt[0]) > 0.1 * popt[0]]
    result = _build_result(run.rid, popt, pcov * max(1.0, chi2 / dof), t, y, s)
    result.alias_chi2 = [(float(f[1][0]), f[0] / dof) for f in others[:3]]
    return result


@dataclass
class TwoIonZeemanFitResult:
    """Structured results from fitting two-ion Zeeman frequency splitting with background J_z^2 coupling."""

    rid: int
    delta_f_hz: float           # Difference in Zeeman frequency delta_f = f1 - f2 (Hz)
    delta_f_err_hz: float
    f1_hz: float                # Ion 1 Zeeman frequency (Hz)
    f1_err_hz: float
    f2_hz: float                # Ion 2 Zeeman frequency (Hz)
    f2_err_hz: float
    chi_rad_s: float            # Background J_z^2 coupling chi fixed from RID 109009 (rad/s)
    tau_s: float                # J_z dephasing coherence time fixed from RID 109009 (s)

    # Nuisance parameters
    A: float
    A_err: float
    y_inf: float
    y_inf_err: float

    # Fit statistics
    chi2: float
    dof: int
    chi2_red: float
    cov: Optional[np.ndarray] = None

    # Measured 2D data
    unq_t_s: Optional[np.ndarray] = None
    unq_phase: Optional[np.ndarray] = None
    grid_p_avg: Optional[np.ndarray] = None  # shape (len(unq_phase), len(unq_t_s))


def fit_two_ion_zeeman_splitting(
    run_or_rid: Union[int, NDScanRun] = 109002,
    chi: Optional[float] = None,
    tau: Optional[float] = None,
    figure_id: Optional[str] = "supplement.bell_state_budget_table",
) -> TwoIonZeemanFitResult:
    """Analyze and globally fit two-ion Zeeman splitting and J_z^2 dynamics for RID 109002.

    Parameters:
        run_or_rid: ARTIQ Run ID (default: 109002) or pre-loaded NDScanRun.
        chi: Background J_z^2 coupling constant chi (rad/s). If None, extracted from RID 109009.
        tau: Background J_z dephasing coherence time (s). If None, extracted from RID 109009.
        figure_id: Provenance identifier for data loading.

    Returns:
        TwoIonZeemanFitResult with fitted Zeeman splitting delta_f and uncertainties.
    """
    if isinstance(run_or_rid, (int, np.integer)):
        rid = int(run_or_rid)
        run = load_experiment(rid, figure_id=figure_id, sort_by_axis=False)
    else:
        run = run_or_rid
        rid = run.rid

    if chi is None or tau is None:
        res_09 = fit_background_jz2_quadrupole(DEFAULT_RID, figure_id=figure_id)
        chi = res_09.chi_rad_s if chi is None else chi
        tau = res_09.tau_s if tau is None else tau

    t_raw = np.asarray(run.raw_axes.get("axis_0", run.axes.get("axis_0")), dtype=float)
    phase_raw = np.asarray(run.raw_axes.get("axis_1", run.axes.get("axis_1")), dtype=float)
    p_avg = np.asarray(run.channels.get("P_avg"), dtype=float)

    n_trials = 100
    for k in ["rf_spectroscopy.RFSpectroscopy.num_trials", "num_trials", "n_trials"]:
        if k in run.params:
            try:
                n_trials = int(round(float(run.params[k])))
                break
            except (ValueError, TypeError):
                pass

    y_err = run.channel_errors.get("P_avg")
    if y_err is None or np.all(y_err == 0):
        y_err = np.array([
            clopper_pearson_uncertainty(int(round(yi * n_trials)), n_trials)
            for yi in p_avg
        ])
    else:
        y_err = np.asarray(y_err, dtype=float)
        y_err = np.where(y_err <= 0, 0.05, y_err)

    # 2D grid representation
    unq_t = np.sort(np.unique(t_raw))
    unq_phase = np.sort(np.unique(phase_raw))
    grid = np.zeros((len(unq_phase), len(unq_t)))
    for i, ti in enumerate(unq_t):
        for j, pj in enumerate(unq_phase):
            mask = np.isclose(t_raw, ti) & np.isclose(phase_raw, pj)
            if np.any(mask):
                grid[j, i] = np.mean(p_avg[mask])

    m_vals = np.array([2.5, 1.5, 0.5, -0.5, -1.5, -2.5])
    dim = 6
    Jp = np.zeros((dim, dim))
    for i in range(dim - 1):
        m = m_vals[i + 1]
        Jp[i, i + 1] = np.sqrt(2.5 * 3.5 - m * (m + 1))
    Jm = Jp.T
    Jy = -0.5j * (Jp - Jm)

    psi_0 = np.zeros(dim)
    psi_0[5] = 1.0
    from scipy.linalg import expm
    R_prep = expm(-1j * np.pi / 2 * Jy)
    psi_prep = R_prep @ psi_0
    R_read0 = expm(1j * np.pi / 2 * Jy)
    R5 = R_read0[5, :]
    W = np.outer(R5, R5.conj()) * np.outer(psi_prep, psi_prep.conj())

    dm2 = np.subtract.outer(m_vals**2, m_vals**2)
    dmn2 = np.subtract.outer(m_vals, m_vals)**2
    dmn = np.subtract.outer(m_vals, m_vals)
    base_cache = {ti: np.exp(-1j * chi * dm2 * ti - dmn2 * ti / tau) for ti in unq_t}

    def fit_model(X, f1, f2, A, y_inf):
        t_arr, p_arr = X
        preds = np.zeros(len(t_arr))
        for i in range(len(t_arr)):
            ti = t_arr[i]
            pi_turn = p_arr[i]
            base = base_cache[ti]
            phi_eff1 = 2.0 * np.pi * (pi_turn - f1 * ti)
            phi_eff2 = 2.0 * np.pi * (pi_turn - f2 * ti)
            fac1 = base * np.exp(1j * dmn * phi_eff1)
            fac2 = base * np.exp(1j * dmn * phi_eff2)
            p1 = np.real(np.sum(W * fac1))
            p2 = np.real(np.sum(W * fac2))
            preds[i] = y_inf + A * (0.5 * (p1 + p2))
        return preds

    p0 = [17.5, -7.0, 0.22, 0.13]
    bounds = ([0.0, -25.0, 0.05, -0.2], [25.0, 0.0, 1.5, 0.5])

    popt, pcov = curve_fit(
        fit_model,
        (t_raw, phase_raw),
        p_avg,
        p0=p0,
        sigma=y_err,
        absolute_sigma=True,
        bounds=bounds,
        maxfev=10000,
    )
    perr = np.sqrt(np.diag(pcov))

    f1, f2, A, y_inf = popt
    f1_err, f2_err, A_err, y_inf_err = perr

    delta_f = f1 - f2
    cov_f1_f2 = pcov[0, 1]
    delta_f_err = float(np.sqrt(f1_err**2 + f2_err**2 - 2.0 * cov_f1_f2))

    resids = p_avg - fit_model((t_raw, phase_raw), *popt)
    chi2 = float(np.sum((resids / y_err)**2))
    dof = len(p_avg) - len(popt)
    chi2_red = chi2 / max(dof, 1)

    return TwoIonZeemanFitResult(
        rid=rid,
        delta_f_hz=float(delta_f),
        delta_f_err_hz=delta_f_err,
        f1_hz=float(f1),
        f1_err_hz=float(f1_err),
        f2_hz=float(f2),
        f2_err_hz=float(f2_err),
        chi_rad_s=float(chi),
        tau_s=float(tau),
        A=float(A),
        A_err=float(A_err),
        y_inf=float(y_inf),
        y_inf_err=float(y_inf_err),
        chi2=chi2,
        dof=dof,
        chi2_red=chi2_red,
        cov=pcov,
        unq_t_s=unq_t,
        unq_phase=unq_phase,
        grid_p_avg=grid,
    )
