"""D5/2 state lifetime analysis from delay time scans.

Analyzes experimental delay time scans to measure the metastable D_5/2 state radiative lifetime.
Handles point filtering for runs where the ion was lost partway through, pools independent trials
sharing the same delay duration, computes binomial confidence intervals (Clopper-Pearson),
and fits exponential decay models (with constrained asymptote y_inf = 1.0) to extract the lifetime tau.
Analyzes the QuenchTest run RID 106701.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import beta

from src.data.ndscan_parser import NDScanRun


def clopper_pearson_uncertainty(k: int, n: int, alpha: float = 0.3173) -> float:
    """Compute the 68.27% (1-sigma) Clopper-Pearson uncertainty for k successes out of n trials."""
    if n <= 0:
        return 0.0
    k = max(0, min(int(round(k)), n))
    lo = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return (hi - lo) / 2.0


def exponential_decay_model(
    t: Union[float, np.ndarray],
    y0: float,
    y_inf: float,
    tau: float,
) -> Union[float, np.ndarray]:
    """Exponential decay of dark state into bright state: y(t) = y0 + (y_inf - y0) * (1 - exp(-t / tau))."""
    t = np.asarray(t, dtype=float)
    return y0 + (y_inf - y0) * (1.0 - np.exp(-t / tau))


def exponential_decay_fixed_inf(
    t: Union[float, np.ndarray],
    y0: float,
    tau: float,
) -> Union[float, np.ndarray]:
    """Exponential decay with unit asymptote y_inf = 1.0: y(t) = y0 + (1.0 - y0) * (1 - exp(-t / tau))."""
    t = np.asarray(t, dtype=float)
    return y0 + (1.0 - y0) * (1.0 - np.exp(-t / tau))


@dataclass
class D52LifetimeResult:
    """Result of D5/2 state lifetime analysis for a single run."""

    rid: Union[int, str]
    # Combined points
    delays: np.ndarray             # Delay durations in seconds
    p_bright: np.ndarray           # Pooled bright probability per delay
    p_bright_err: np.ndarray       # 1-sigma Clopper-Pearson uncertainty per delay
    n_trials: np.ndarray           # Total ion trials per delay
    k_bright: np.ndarray           # Total bright counts per delay
    num_unique_delays: int

    # Primary fit (constrained asymptote y_inf = 1.0): y(t) = y0 + (1 - y0) * (1 - exp(-t / tau))
    tau: float
    tau_err: float
    y0: float
    y0_err: float
    y_inf: float = 1.0
    chi2: float = 0.0
    dof: int = 0
    chi2_red: float = 0.0
    cov: Optional[np.ndarray] = None

    # Auxiliary unconstrained fit: y(t) = y0 + (y_inf - y0) * (1 - exp(-t / tau))
    tau_free: float = 0.0
    tau_free_err: float = 0.0
    y0_free: float = 0.0
    y0_free_err: float = 0.0
    y_inf_free: float = 0.0
    y_inf_free_err: float = 0.0
    chi2_free: float = 0.0
    dof_free: int = 0
    chi2_red_free: float = 0.0
    cov_free: Optional[np.ndarray] = None

    # Filtering metadata
    total_raw_points: int = 0
    kept_points_count: int = 0
    discarded_points_count: int = 0
    cut_index: Optional[int] = None

    def eval(self, t: np.ndarray, model: str = "constrained") -> np.ndarray:
        """Evaluate the fitted curve, clamped strictly to physical bounds [0, 1]."""
        t = np.asarray(t, dtype=float)
        if model == "free":
            curve = exponential_decay_model(t, self.y0_free, self.y_inf_free, self.tau_free)
        else:
            curve = exponential_decay_fixed_inf(t, self.y0, self.tau)
        return np.clip(curve, 0.0, 1.0)


def filter_lifetime_scan(
    run: NDScanRun,
    target_discard_delay: Optional[float] = 2.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Filter scan points by truncating after the ion loss event if applicable.

    For a run in which the ion was lost during the second measurement at ``target_discard_delay``,
    that measurement and all later ones are discarded. For runs without ion loss (like RID 106701)
    target_discard_delay is set to None and every point is kept.
    """
    x_raw = run.raw_axes.get("axis_0", run.axes.get("axis_0"))
    y_raw = run.raw_channels.get("P_avg", run.channels.get("P_avg"))
    y_err_raw = run.raw_channel_errors.get("P_avg", run.channel_errors.get("P_avg"))

    if x_raw is None or y_raw is None:
        raise ValueError(f"Run {run.rid} missing required axis_0 or channel P_avg")

    if target_discard_delay is not None:
        match_indices = np.where(np.isclose(x_raw, target_discard_delay, atol=1e-3))[0]
        if len(match_indices) >= 2:
            cut_idx = int(match_indices[1])
        else:
            cut_idx = len(x_raw)
    else:
        cut_idx = len(x_raw)

    x_kept = np.array(x_raw[:cut_idx], dtype=float)
    y_kept = np.array(y_raw[:cut_idx], dtype=float)
    y_err_kept = np.array(y_err_raw[:cut_idx], dtype=float) if y_err_raw is not None else np.zeros_like(y_kept)

    return x_kept, y_kept, y_err_kept, cut_idx


def combine_trials_by_delay(
    delays: np.ndarray,
    p_bright: np.ndarray,
    ion_trials_per_point: int = 40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool measurements that share the same delay duration into combined binomial trials."""
    unique_delays = np.sort(np.unique(delays))
    comb_p = []
    comb_err = []
    comb_n = []
    comb_k = []

    for d in unique_delays:
        mask = np.isclose(delays, d, atol=1e-4)
        ps = p_bright[mask]
        n_pts = len(ps)
        n_trials = n_pts * ion_trials_per_point
        ks = np.round(ps * ion_trials_per_point).astype(int)
        k_tot = int(np.sum(ks))
        p_val = float(k_tot / n_trials)
        err_val = clopper_pearson_uncertainty(k_tot, n_trials)

        comb_p.append(p_val)
        comb_err.append(err_val)
        comb_n.append(n_trials)
        comb_k.append(k_tot)

    return (
        unique_delays,
        np.array(comb_p, dtype=float),
        np.array(comb_err, dtype=float),
        np.array(comb_n, dtype=int),
        np.array(comb_k, dtype=int),
    )


def _fit_lifetime_curves(
    u_delays: np.ndarray,
    u_p: np.ndarray,
    u_err: np.ndarray,
) -> Tuple[Tuple[np.ndarray, np.ndarray, float, int, float], Tuple[np.ndarray, np.ndarray, float, int, float]]:
    """Fit both constrained asymptote (y_inf=1.0) and unconstrained exponential models."""
    # Constrained model: y_inf = 1.0
    popt_inf, pcov_inf = curve_fit(
        exponential_decay_fixed_inf,
        u_delays,
        u_p,
        p0=[0.0, 1.2],
        bounds=([-0.1, 0.01], [0.1, 10.0]),
        sigma=u_err,
        absolute_sigma=True,
    )
    residuals_inf = u_p - exponential_decay_fixed_inf(u_delays, *popt_inf)
    chi2_inf = float(np.sum((residuals_inf / u_err) ** 2))
    dof_inf = len(u_delays) - len(popt_inf)
    chi2_red_inf = chi2_inf / dof_inf if dof_inf > 0 else 0.0

    # Unconstrained model
    popt_free, pcov_free = curve_fit(
        exponential_decay_model,
        u_delays,
        u_p,
        p0=[0.0, 1.0, 1.2],
        bounds=([-0.1, 0.5, 0.01], [0.1, 2.0, 10.0]),
        sigma=u_err,
        absolute_sigma=True,
    )
    residuals_free = u_p - exponential_decay_model(u_delays, *popt_free)
    chi2_free = float(np.sum((residuals_free / u_err) ** 2))
    dof_free = len(u_delays) - len(popt_free)
    chi2_red_free = chi2_free / dof_free if dof_free > 0 else 0.0

    return (
        (popt_inf, pcov_inf, chi2_inf, dof_inf, chi2_red_inf),
        (popt_free, pcov_free, chi2_free, dof_free, chi2_red_free),
    )


def analyze_d52_lifetime(
    run: NDScanRun,
    target_discard_delay: Optional[float] = 2.6,
    ion_trials_per_point: Optional[int] = None,
) -> D52LifetimeResult:
    """Analyze D5/2 lifetime from a single NDScanRun."""
    # Infer ion trials per point from parameters if not specified:
    # 2 ions -> 40 ion trials per point; 1 ion -> 20 ion trials per point
    if ion_trials_per_point is None:
        num_ions = float(run.params.get("readout_simple.Readout.num_ions", 1.0))
        trials = float(run.params.get("quench_test.QuenchTest.trials", 20.0))
        ion_trials_per_point = int(num_ions * trials)

    # 1. Filter points (runs with ion loss only)
    x_kept, y_kept, _, cut_idx = filter_lifetime_scan(
        run, target_discard_delay=target_discard_delay
    )
    total_raw_points = len(run.raw_axes.get("axis_0", run.axes.get("axis_0")))

    # 2. Combine trials sharing delay duration
    u_delays, u_p, u_err, u_n, u_k = combine_trials_by_delay(
        x_kept, y_kept, ion_trials_per_point=ion_trials_per_point
    )

    # 3. Fit models
    res_inf, res_free = _fit_lifetime_curves(u_delays, u_p, u_err)
    popt_inf, pcov_inf, chi2_inf, dof_inf, chi2_red_inf = res_inf
    popt_free, pcov_free, chi2_free, dof_free, chi2_red_free = res_free

    perr_inf = np.sqrt(np.diag(pcov_inf))
    perr_free = np.sqrt(np.diag(pcov_free))

    return D52LifetimeResult(
        rid=run.rid,
        delays=u_delays,
        p_bright=u_p,
        p_bright_err=u_err,
        n_trials=u_n,
        k_bright=u_k,
        num_unique_delays=len(u_delays),
        # Primary fit: constrained unit asymptote y_inf = 1.0
        tau=float(popt_inf[1]),
        tau_err=float(perr_inf[1]),
        y0=float(popt_inf[0]),
        y0_err=float(perr_inf[0]),
        y_inf=1.0,
        chi2=chi2_inf,
        dof=dof_inf,
        chi2_red=chi2_red_inf,
        cov=pcov_inf,
        # Auxiliary fit: unconstrained
        tau_free=float(popt_free[2]),
        tau_free_err=float(perr_free[2]),
        y0_free=float(popt_free[0]),
        y0_free_err=float(perr_free[0]),
        y_inf_free=float(popt_free[1]),
        y_inf_free_err=float(perr_free[1]),
        chi2_free=chi2_free,
        dof_free=dof_free,
        chi2_red_free=chi2_red_free,
        cov_free=pcov_free,
        total_raw_points=total_raw_points,
        kept_points_count=len(x_kept),
        discarded_points_count=total_raw_points - len(x_kept),
        cut_index=cut_idx if cut_idx < total_raw_points else None,
    )


LIFETIME_RID = 106701  # QuenchTest, one ion, 20 trials per point


def d52_lifetime(figure_id: Optional[str] = None) -> D52LifetimeResult:
    """D5/2 lifetime: unit-asymptote fit of the single-ion quench scan RID 106701, all points kept."""
    from src.data.loader import load_experiment

    return analyze_d52_lifetime(load_experiment(LIFETIME_RID, figure_id=figure_id, sort_by_axis=False),
                                target_discard_delay=None, ion_trials_per_point=20)
