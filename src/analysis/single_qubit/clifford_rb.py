"""Analysis and fitting for logical single-qubit Clifford randomized benchmarking.

Supports both:
1. Leakage-aware randomized benchmarking (the odd-robust runs RIDs 110712-110736) measuring both leakage (erasures)
   and in-subspace populations to determine per-Clifford fidelity and error breakdown.
2. Single- and dual-run Clifford RB exponential decay fitting.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import beta

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import RESULTS_DIR

# Manifold dimension d = 6 (trapped-ion qudit D5/2 manifold)
MANIFOLD_DIMENSION = 6
BASE_ONE_SIXTH = 1.0 / MANIFOLD_DIMENSION


def clopper_pearson_uncertainty(k: int, n: int, alpha: float = 0.3173) -> float:
    """Compute 68.27% (1-sigma) Clopper-Pearson binomial uncertainty for k successes in n trials."""
    if n <= 0:
        return 0.0
    k = max(0, min(int(round(k)), n))
    lo = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return (hi - lo) / 2.0


def binom_onesided(k: int, N: int) -> Tuple[float, float]:
    """Returns the estimated source probability and 1-sigma Clopper-Pearson uncertainty.

    Matches `oitg.errorbars.binom_onesided` using 68.27% confidence interval (alpha = 0.3173).
    """
    if N <= 0:
        return 0.0, 0.0
    if k > N or k < 0:
        raise ValueError(f"k must be between 0 and N (k={k}, N={N})")
    p = float(k) / float(N)
    err = clopper_pearson_uncertainty(k, N, alpha=0.3173)
    return p, err


def leakage_rb_curves(
    m: np.ndarray,
    t_inf: float,
    t0: float,
    lam: float,
    b: float,
    p: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Erasure and P(qubit_state | not erased) after m Cliffords.

    Code-space population T = t_inf + (t0 - t_inf) lam^m; polarization
    D = b t0 q^m with q = p (1 - leakage rate), so P = 1/2 + D / (2T).
    """
    m = np.asarray(m, dtype=float)
    t = t_inf + (t0 - t_inf) * lam**m
    q = p * (1.0 - (1.0 - t_inf) * (1.0 - lam))
    # Safeguard against zero code-space population in division
    t_safe = np.where(np.abs(t) > 1e-15, t, 1e-15)
    return 1.0 - t, 0.5 + b * t0 * q**m / (2.0 * t_safe)


@dataclass
class CliffordRBFitResult:
    """Results of fitting Clifford randomized benchmarking decay in a 6-level manifold."""

    # 1. Leakage-aware RB fit parameters
    t0: float = 1.0
    t0_err: float = 0.0
    lambda_: float = 1.0
    lambda_err: float = 0.0
    contrast: float = 1.0
    contrast_err: float = 0.0
    p: float = 1.0
    p_err: float = 0.0
    leakage_rate: float = 0.0  # Leakage error per Clifford
    leakage_rate_err: float = 0.0
    fidelity: float = 1.0  # Total per-Clifford fidelity (leakage counted as error)
    fidelity_err: float = 0.0
    ed_fidelity: float = 1.0  # Error-detected fidelity per Clifford (within subspace)
    ed_fidelity_err: float = 0.0
    leakage_fraction: float = 0.0  # Leakage contribution to total infidelity
    leakage_fraction_err: float = 0.0
    reduced_chi2: float = 1.0
    dof: int = 1
    chi2: float = 0.0
    t_inf: float = 0.0
    params: np.ndarray = field(default_factory=lambda: np.array([]))
    pcov: Optional[np.ndarray] = None

    # Measured pooled points and error bars
    unique_lengths: np.ndarray = field(default_factory=lambda: np.array([]))
    total_trials: np.ndarray = field(default_factory=lambda: np.array([]))
    total_leaked: np.ndarray = field(default_factory=lambda: np.array([]))
    total_zero: np.ndarray = field(default_factory=lambda: np.array([]))
    total_accepted: np.ndarray = field(default_factory=lambda: np.array([]))
    erasure_meas: np.ndarray = field(default_factory=lambda: np.array([]))
    erasure_meas_err: np.ndarray = field(default_factory=lambda: np.array([]))
    p_avg_meas: np.ndarray = field(default_factory=lambda: np.array([]))
    p_avg_meas_err: np.ndarray = field(default_factory=lambda: np.array([]))
    fidelity_meas: np.ndarray = field(default_factory=lambda: np.array([]))
    fidelity_meas_err: np.ndarray = field(default_factory=lambda: np.array([]))
    in_subspace_meas: np.ndarray = field(default_factory=lambda: np.array([]))
    in_subspace_meas_err: np.ndarray = field(default_factory=lambda: np.array([]))

    # 2. Exponential-decay fit attributes
    amplitude_float: float = 0.0
    amplitude_float_err: float = 0.0
    decay_rate_float: float = 0.0
    decay_rate_float_err: float = 0.0
    decay_constant_float: float = 0.0
    decay_constant_float_err: float = 0.0
    p_float: float = 0.0
    p_float_err: float = 0.0
    baseline_float: float = 0.0
    baseline_float_err: float = 0.0
    r_float: float = 0.0
    r_float_err: float = 0.0
    chi2_float: float = 0.0
    dof_float: int = 0
    reduced_chi2_float: float = 0.0

    amplitude_onesixth: float = 0.0
    amplitude_onesixth_err: float = 0.0
    decay_rate_onesixth: float = 0.0
    decay_rate_onesixth_err: float = 0.0
    decay_constant_onesixth: float = 0.0
    decay_constant_onesixth_err: float = 0.0
    p_onesixth: float = 0.0
    p_onesixth_err: float = 0.0
    baseline_onesixth: float = BASE_ONE_SIXTH
    r_onesixth: float = 0.0
    r_onesixth_err: float = 0.0
    chi2_onesixth: float = 0.0
    dof_onesixth: int = 0
    reduced_chi2_onesixth: float = 0.0

    # Dense curve coordinates
    m_dense: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_curve_float: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_curve_float_err: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_curve_onesixth: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_curve_onesixth_err: np.ndarray = field(default_factory=lambda: np.array([]))
    cov_float: Optional[np.ndarray] = None
    cov_onesixth: Optional[np.ndarray] = None

    # Properties
    @property
    def r_clifford(self) -> float:
        """Total per-Clifford error rate (infidelity)."""
        if self.fidelity < 1.0 and self.fidelity > 0.0:
            return 1.0 - self.fidelity
        return self.r_onesixth if self.r_onesixth > 0 else self.r_float

    @property
    def r_clifford_err(self) -> float:
        """Uncertainty on total per-Clifford error rate."""
        if self.fidelity_err > 0.0:
            return self.fidelity_err
        return self.r_onesixth_err if self.r_onesixth_err > 0 else self.r_float_err

    @property
    def r_in_subspace(self) -> float:
        return 1.0 - self.ed_fidelity

    @property
    def r_in_subspace_err(self) -> float:
        return self.ed_fidelity_err

    @property
    def err_tot_meas(self) -> np.ndarray:
        """Measured total sequence error (1 - fidelity_meas) at each sequence length."""
        return 1.0 - self.fidelity_meas

    @property
    def err_post_meas(self) -> np.ndarray:
        """Measured post-selected sequence error (removing leakage) at each sequence length."""
        return self.in_subspace_meas

    def eval_curves(
        self, m: np.ndarray, params: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate leakage error, in-subspace error, and combined fidelity curves.

        Returns:
            Tuple of (leakage_error, in_subspace_error, fidelity):
                - leakage_error: E(m) = 1 - T(m)
                - in_subspace_error: 1 - P(m) (conditional error within code space)
                - fidelity: F(m) = T(m) * P(m) = (1 - E(m)) * P(m)
        """
        p_use = params if params is not None else self.params
        if len(p_use) == 5:
            ti = float(p_use[4])
            pars = p_use[:4]
        elif len(p_use) == 4:
            ti = self.t_inf
            pars = p_use
        else:
            m = np.asarray(m, dtype=float)
            ones = np.ones_like(m)
            return np.zeros_like(m), np.zeros_like(m), ones

        e, p_cond = leakage_rb_curves(m, ti, *pars)
        sub_err = 1.0 - p_cond
        fid = (1.0 - e) * p_cond
        return np.clip(e, 0.0, 1.0), np.clip(sub_err, 0.0, 1.0), np.clip(fid, 0.0, 1.0)

    def eval_with_uncertainty(
        self, m: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate curves and their 1-sigma uncertainties using parameter covariance.

        Returns:
            Tuple of (e_fit, e_err, sub_fit, sub_err, f_fit, f_err).
        """
        m = np.asarray(m, dtype=float)
        e_fit, sub_fit, f_fit = self.eval_curves(m)

        if self.pcov is None or len(self.params) not in (4, 5):
            zeros = np.zeros_like(m)
            return e_fit, zeros, sub_fit, zeros, f_fit, zeros

        step = 1e-6
        n_p = len(self.params)
        jac_e, jac_sub, jac_f = [], [], []
        for i in range(n_p):
            p_p = self.params.copy()
            p_p[i] += step
            p_m = self.params.copy()
            p_m[i] -= step

            ep, subp, fp = self.eval_curves(m, params=p_p)
            em, subm, fm = self.eval_curves(m, params=p_m)

            jac_e.append((ep - em) / (2.0 * step))
            jac_sub.append((subp - subm) / (2.0 * step))
            jac_f.append((fp - fm) / (2.0 * step))

        jac_e = np.array(jac_e)
        jac_sub = np.array(jac_sub)
        jac_f = np.array(jac_f)

        var_e = np.sum((jac_e.T @ self.pcov) * jac_e.T, axis=1)
        var_sub = np.sum((jac_sub.T @ self.pcov) * jac_sub.T, axis=1)
        var_f = np.sum((jac_f.T @ self.pcov) * jac_f.T, axis=1)

        e_err = np.sqrt(np.maximum(0.0, var_e))
        sub_err = np.sqrt(np.maximum(0.0, var_sub))
        f_err = np.sqrt(np.maximum(0.0, var_f))

        return e_fit, e_err, sub_fit, sub_err, f_fit, f_err


@dataclass
class MultiSubspaceRBFitResult:
    """Container holding Clifford RB fit results across multiple subspaces.

    Attributes:
        subspaces: Mapping from subspace identifier ('logical', 'first_order', 'second_order')
            to CliffordRBFitResult.
        rids: Mapping from subspace identifier to experiment RID.
    """

    subspaces: Dict[str, CliffordRBFitResult] = field(default_factory=dict)
    rids: Dict[str, int] = field(default_factory=dict)

    @property
    def logical(self) -> CliffordRBFitResult:
        if "logical" in self.subspaces:
            return self.subspaces["logical"]
        return next(iter(self.subspaces.values()))

    def __getitem__(self, key: Union[str, int]) -> CliffordRBFitResult:
        if isinstance(key, int):
            for k, r in self.rids.items():
                if r == key:
                    return self.subspaces[k]
            raise KeyError(f"RID {key} not found in {self.rids}")
        if key in self.subspaces:
            return self.subspaces[key]
        for k, r in self.rids.items():
            if str(r) == str(key):
                return self.subspaces[k]
        raise KeyError(f"Subspace '{key}' not found in {list(self.subspaces.keys())}")

    def items(self):
        return self.subspaces.items()


def fit_leakage_rb(
    lengths: np.ndarray,
    n_trials: np.ndarray,
    n_leaked: np.ndarray,
    n_zero: np.ndarray,
) -> CliffordRBFitResult:
    """Fit leakage-aware randomized benchmarking to pooled counts.

    Parameters:
        lengths: Sequence lengths m (unique points).
        n_trials: Total trials at each sequence length.
        n_leaked: Number of erased / leaked trials at each sequence length.
        n_zero: Number of trials measuring qubit state 0 (conditioned on not erased).

    The code-space population asymptote t_inf is a free fit parameter; the measured fractions carry
    standard errors sqrt(p (1 - p) / N).

    Returns:
        CliffordRBFitResult dataclass with fitted parameters and derived metrics.
    """
    lengths = np.asarray(lengths, dtype=float)
    n_trials = np.asarray(n_trials, dtype=np.int64)
    n_leaked = np.asarray(n_leaked, dtype=np.int64)
    n_zero = np.asarray(n_zero, dtype=np.int64)
    n_accepted = n_trials - n_leaked
    keep = n_accepted > 0

    e = n_leaked / n_trials
    pa = np.where(keep, n_zero / np.maximum(n_accepted, 1), np.nan)
    ee = np.sqrt(np.maximum(e * (1.0 - e), 1.0 / n_trials) / n_trials)
    pe = np.sqrt(np.maximum(pa * (1.0 - pa), 1.0 / np.maximum(n_accepted, 1)) / np.maximum(n_accepted, 1))

    dof = len(lengths) + int(np.sum(keep)) - 5
    if dof <= 0:
        raise ValueError("Not enough data points for the leakage RB fit")

    first = int(np.argmin(lengths))
    t0_guess = float(np.clip(1.0 - e[first], 0.06, 0.999))
    b_guess = 0.95
    if keep[first]:
        b_guess = float(np.clip(2.0 * pa[first] - 1.0, 0.01, 0.999))

    p0 = [t0_guess, 0.99, b_guess, 0.98, 0.2]
    bounds = ([0.05, 0.5, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 0.95])

    def resid(x):
        ti = x[4]
        ce, cp = leakage_rb_curves(lengths, ti, *x[:4])
        return np.concatenate([(ce - e) / ee, ((cp - pa) / pe)[keep]])

    f = least_squares(resid, p0, bounds=bounds)
    popt = f.x
    reduced_chi2 = float(np.sum(f.fun**2) / dof)
    pcov = np.linalg.pinv(f.jac.T @ f.jac) * max(1.0, reduced_chi2)

    actual_t_inf = float(popt[4])

    def derived(params):
        ti = params[4]
        _, lam, _, p = params[:4]
        leak = (1.0 - ti) * (1.0 - lam)
        fid = (1.0 - leak) * (1.0 + p) / 2.0
        frac = leak / (1.0 - fid) if fid < 1.0 else np.nan
        return np.array([leak, fid, (1.0 + p) / 2.0, frac])

    step = 1e-7
    jac = np.array(
        [
            (derived(popt + step * e_vec) - derived(popt - step * e_vec)) / (2 * step)
            for e_vec in np.eye(len(popt))
        ]
    ).T
    derived_values = derived(popt)
    derived_errs = np.sqrt(np.abs(np.diag(jac @ pcov @ jac.T)))
    param_names = ("rb_T0", "rb_lambda", "rb_contrast", "rb_p") + ("rb_t_inf",)
    derived_names = (
        "rb_leakage_rate",
        "rb_fidelity",
        "rb_ed_fidelity",
        "rb_leakage_fraction",
    )
    names = param_names + derived_names
    values = np.concatenate([popt, derived_values])
    errors = np.concatenate([np.sqrt(np.diag(pcov)), derived_errs])
    val_dict = {n: (float(v), float(s)) for n, v, s in zip(names, values, errors)}

    # Measured combined fidelity and in-subspace error at each m
    fidelity_meas, fidelity_meas_err = np.array(
        [binom_onesided(int(k), int(n)) for k, n in zip(n_zero, n_trials)]
    ).T
    in_subspace_meas = 1.0 - pa
    in_subspace_meas_err = pe

    return CliffordRBFitResult(
        t0=float(popt[0]),
        t0_err=float(np.sqrt(pcov[0, 0])),
        lambda_=float(popt[1]),
        lambda_err=float(np.sqrt(pcov[1, 1])),
        contrast=float(popt[2]),
        contrast_err=float(np.sqrt(pcov[2, 2])),
        p=float(popt[3]),
        p_err=float(np.sqrt(pcov[3, 3])),
        leakage_rate=val_dict["rb_leakage_rate"][0],
        leakage_rate_err=val_dict["rb_leakage_rate"][1],
        fidelity=val_dict["rb_fidelity"][0],
        fidelity_err=val_dict["rb_fidelity"][1],
        ed_fidelity=val_dict["rb_ed_fidelity"][0],
        ed_fidelity_err=val_dict["rb_ed_fidelity"][1],
        leakage_fraction=val_dict["rb_leakage_fraction"][0],
        leakage_fraction_err=val_dict["rb_leakage_fraction"][1],
        reduced_chi2=reduced_chi2,
        dof=dof,
        chi2=reduced_chi2 * dof,
        t_inf=actual_t_inf,
        params=popt,
        pcov=pcov,
        unique_lengths=lengths,
        total_trials=n_trials,
        total_leaked=n_leaked,
        total_zero=n_zero,
        total_accepted=n_accepted,
        erasure_meas=e,
        erasure_meas_err=ee,
        p_avg_meas=pa,
        p_avg_meas_err=pe,
        fidelity_meas=fidelity_meas,
        fidelity_meas_err=fidelity_meas_err,
        in_subspace_meas=in_subspace_meas,
        in_subspace_meas_err=in_subspace_meas_err,
    )


DEFAULT_ODD_ROBUST_RIDS: Tuple[int, ...] = (110712, 110720, 110728, 110736)


def extract_odd_robust_counts(
    rids: Sequence[int] = DEFAULT_ODD_ROBUST_RIDS,
) -> Dict[int, Dict[int, np.ndarray]]:
    """Extract and pool level readout counts from odd-robust Clifford RB experiments.

    Returns:
        Mapping {qubit_state: {m: counts[8]}} where counts contains [S, m52, m32, m12, p12, p32, p52, none].
    """
    from src.data.loader import load_experiment

    levels = ["S", "m52", "m32", "m12", "p12", "p32", "p52", "none"]
    pooled: Dict[int, Dict[int, np.ndarray]] = {}
    for rid in rids:
        r = load_experiment(rid)
        trials = int(r.params.get("rb_qec_diag.RBQECOddRobust.trials", 50))
        m_arr = r.raw_axes["axis_0"].astype(int)
        qs_arr = r.raw_axes["axis_1"].astype(int)
        p_mat = np.column_stack([r.raw_channels[f"Lvl_{lvl}"] for lvl in levels])
        for i in range(len(m_arr)):
            if not np.all(np.isfinite(p_mat[i])):
                continue
            c = np.rint(p_mat[i] * trials).astype(int)
            d = pooled.setdefault(int(qs_arr[i]), {})
            d[int(m_arr[i])] = d.get(int(m_arr[i]), np.zeros(8, int)) + c
    return pooled


def fit_subspace_rb_odd_robust(
    rids: Sequence[int] = DEFAULT_ODD_ROBUST_RIDS,
) -> MultiSubspaceRBFitResult:
    """Fit leakage-aware Clifford RB across all 3 subspaces for odd-robust Clifford runs.

    Parameters:
        rids: Sequence of experiment RIDs to pool (default: 110712, 110720, 110728, 110736).

    Returns:
        MultiSubspaceRBFitResult containing 'logical' (5/2), 'first_order' (3/2), and 'second_order' (1/2).
    """
    subspace_keys = {0: "logical", 1: "first_order", 2: "second_order"}
    pooled = extract_odd_robust_counts(rids)
    subspaces: Dict[str, CliffordRBFitResult] = {}
    rids_map: Dict[str, int] = {}

    for qs in (0, 1, 2):
        if qs not in pooled:
            continue
        ms = np.array(sorted(pooled[qs].keys()), dtype=float)
        n = np.array([pooled[qs][int(m)].sum() for m in ms], dtype=np.int64)
        pairs = np.array(
            [pooled[qs][int(m)][1 + qs] + pooled[qs][int(m)][6 - qs] for m in ms],
            dtype=np.int64,
        )
        n_leak = n - pairs
        n_target = np.array([pooled[qs][int(m)][1 + qs] for m in ms], dtype=np.int64)

        fit_res = fit_leakage_rb(
            lengths=ms,
            n_trials=n,
            n_leaked=n_leak,
            n_zero=n_target,
        )
        key = subspace_keys[qs]
        subspaces[key] = fit_res
        rids_map[key] = rids[0]

    return MultiSubspaceRBFitResult(subspaces=subspaces, rids=rids_map)


def fit_clifford_rb(rids: Sequence[int]) -> MultiSubspaceRBFitResult:
    """Fit Clifford randomized benchmarking decay of the odd-robust Clifford runs ``rids`` in all three
    subspaces (``fit_subspace_rb_odd_robust``)."""
    return fit_subspace_rb_odd_robust(rids)


def save_clifford_rb_results(
    res: MultiSubspaceRBFitResult,
    output_dir: Optional[Path] = None,
    rids: Tuple[int, ...] = (),
) -> Tuple[Path, Path]:
    """Save Clifford RB fit parameters and uncertainties to JSON and TXT in results/."""
    out_dir = Path(output_dir or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "clifford_rb_results.json"
    txt_path = out_dir / "clifford_rb_results.txt"

    rid_list = list(rids)

    subspace_labels = {
        "logical": "Logical subspace (|0_L>, |1_L>)",
        "first_order": "1st order error subspace",
        "second_order": "2nd order error subspace",
    }
    subspaces_data = {}
    for k, sub_res in res.items():
        r = res.rids.get(k, None)
        subspaces_data[k] = {
            "rid": r,
            "label": subspace_labels.get(k, k),
            "fidelity": sub_res.fidelity,
            "fidelity_err": sub_res.fidelity_err,
            "infidelity": sub_res.r_clifford,
            "infidelity_err": sub_res.r_clifford_err,
            "leakage_rate": sub_res.leakage_rate,
            "leakage_rate_err": sub_res.leakage_rate_err,
            "ed_fidelity": sub_res.ed_fidelity,
            "ed_fidelity_err": sub_res.ed_fidelity_err,
            "in_subspace_error": sub_res.r_in_subspace,
            "in_subspace_error_err": sub_res.r_in_subspace_err,
            "leakage_fraction": sub_res.leakage_fraction,
            "leakage_fraction_err": sub_res.leakage_fraction_err,
            "t0": sub_res.t0,
            "t0_err": sub_res.t0_err,
            "lambda": sub_res.lambda_,
            "lambda_err": sub_res.lambda_err,
            "contrast_b": sub_res.contrast,
            "contrast_b_err": sub_res.contrast_err,
            "p": sub_res.p,
            "p_err": sub_res.p_err,
            "t_inf": sub_res.t_inf,
            "reduced_chi2": sub_res.reduced_chi2,
            "dof": sub_res.dof,
            "chi2": sub_res.chi2,
            "unique_lengths": sub_res.unique_lengths.tolist(),
            "total_trials": sub_res.total_trials.tolist(),
            "total_leaked": sub_res.total_leaked.tolist(),
            "total_zero": sub_res.total_zero.tolist(),
        }

    log_res = res.logical
    block_keys = ("logical", "first_order", "second_order")
    average = None
    if all(key in res.subspaces for key in block_keys):
        blocks = [res.subspaces[key] for key in block_keys]
        fidelity = float(np.mean([block.fidelity for block in blocks]))
        uncertainty = float(np.linalg.norm([block.fidelity_err for block in blocks])/3)
        average = {
            "subspaces": list(block_keys),
            "weighting": "Equal weight per block; non-post-selected",
            "fidelity": fidelity,
            "fidelity_err": uncertainty,
            "infidelity": 1.0-fidelity,
            "infidelity_err": uncertainty,
            "uncertainty_assumption": "Independent statistical fit errors; shared systematic uncertainties excluded",
        }
    data: Dict[str, Any] = {
        "rids": rid_list,
        "subspaces": subspaces_data,
        "three_block_average": average,
        "leakage_rb_fit": {
            "fidelity_per_clifford": log_res.fidelity,
            "fidelity_per_clifford_err": log_res.fidelity_err,
            "infidelity_per_clifford": 1.0 - log_res.fidelity,
            "infidelity_per_clifford_err": log_res.fidelity_err,
            "leakage_rate_per_clifford": log_res.leakage_rate,
            "leakage_rate_per_clifford_err": log_res.leakage_rate_err,
            "ed_fidelity_per_clifford": log_res.ed_fidelity,
            "ed_fidelity_per_clifford_err": log_res.ed_fidelity_err,
            "in_subspace_error_per_clifford": 1.0 - log_res.ed_fidelity,
            "in_subspace_error_per_clifford_err": log_res.ed_fidelity_err,
            "leakage_fraction": log_res.leakage_fraction,
            "leakage_fraction_err": log_res.leakage_fraction_err,
            "t0": log_res.t0,
            "t0_err": log_res.t0_err,
            "lambda": log_res.lambda_,
            "lambda_err": log_res.lambda_err,
            "contrast_b": log_res.contrast,
            "contrast_b_err": log_res.contrast_err,
            "p": log_res.p,
            "p_err": log_res.p_err,
            "t_inf": log_res.t_inf,
            "reduced_chi2": log_res.reduced_chi2,
            "dof": log_res.dof,
            "chi2": log_res.chi2,
        },
        "rb_model_onesixth": {
            "amplitude": log_res.contrast,
            "amplitude_err": log_res.contrast_err,
            "decay_rate_per_clifford": 1.0 - log_res.fidelity,
            "decay_rate_per_clifford_err": log_res.fidelity_err,
            "decay_constant_cliffords": 1.0 / max(1e-8, 1.0 - log_res.fidelity),
            "decay_constant_cliffords_err": log_res.fidelity_err / max(1e-8, (1.0 - log_res.fidelity) ** 2),
            "p": log_res.p,
            "p_err": log_res.p_err,
            "baseline": log_res.baseline_onesixth,
            "r_6": 1.0 - log_res.fidelity,
            "r_6_err": log_res.fidelity_err,
            "r_6_percent": (1.0 - log_res.fidelity) * 100.0,
            "r_6_percent_err": log_res.fidelity_err * 100.0,
            "fidelity_6": log_res.fidelity,
            "fidelity_6_err": log_res.fidelity_err,
            "fidelity_6_percent": log_res.fidelity * 100.0,
            "fidelity_6_percent_err": log_res.fidelity_err * 100.0,
            "r_qubit": 0.5 * (1.0 - log_res.p),
            "r_qubit_err": 0.5 * log_res.p_err,
            "fidelity_qubit": 1.0 - 0.5 * (1.0 - log_res.p),
            "chi2": log_res.chi2,
            "dof": log_res.dof,
            "reduced_chi2": log_res.reduced_chi2,
        },
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    l_res = res.subspaces.get("logical", log_res)
    f_res = res.subspaces.get("first_order", None)
    s_res = res.subspaces.get("second_order", None)

    def f_pct(v, e):
        return f"{v * 100:.3f}% +/- {e * 100:.3f}%"

    def f_val(v, e):
        return f"{v:.5f} +/- {e:.5f}"

    l_rid = res.rids["logical"]
    f_rid = res.rids["first_order"]
    s_rid = res.rids["second_order"]

    txt_lines = [
        "=" * 88,
        "LOGICAL SINGLE-QUBIT CLIFFORD RANDOMIZED BENCHMARKING REPORT",
        f"Run IDs: {', '.join(map(str, rid_list))}",
        "Leakage-aware RB with Simultaneous Subspace Population Readout across 6-Level Manifold",
        "=" * 88,
        "",
        f"{'Metric':<34} {f'Logical ({l_rid})':<22} {f'1st Order ({f_rid})':<22} {f'2nd Order ({s_rid})':<22}",
        "-" * 88,
        f"{'Total Fidelity F_6:':<34} {f_pct(l_res.fidelity, l_res.fidelity_err):<22} "
        f"{(f_pct(f_res.fidelity, f_res.fidelity_err) if f_res else 'N/A'):<22} "
        f"{(f_pct(s_res.fidelity, s_res.fidelity_err) if s_res else 'N/A'):<22}",
        f"{'Total Infidelity r_6:':<34} {f_pct(1.0 - l_res.fidelity, l_res.fidelity_err):<22} "
        f"{(f_pct(1.0 - f_res.fidelity, f_res.fidelity_err) if f_res else 'N/A'):<22} "
        f"{(f_pct(1.0 - s_res.fidelity, s_res.fidelity_err) if s_res else 'N/A'):<22}",
        f"{'Leakage Rate per Clifford:':<34} {f_pct(l_res.leakage_rate, l_res.leakage_rate_err):<22} "
        f"{(f_pct(f_res.leakage_rate, f_res.leakage_rate_err) if f_res else 'N/A'):<22} "
        f"{(f_pct(s_res.leakage_rate, s_res.leakage_rate_err) if s_res else 'N/A'):<22}",
        f"{'Error-Detected Fidelity F_ED:':<34} {f_pct(l_res.ed_fidelity, l_res.ed_fidelity_err):<22} "
        f"{(f_pct(f_res.ed_fidelity, f_res.ed_fidelity_err) if f_res else 'N/A'):<22} "
        f"{(f_pct(s_res.ed_fidelity, s_res.ed_fidelity_err) if s_res else 'N/A'):<22}",
        f"{'In-Subspace Error:':<34} {f_pct(1.0 - l_res.ed_fidelity, l_res.ed_fidelity_err):<22} "
        f"{(f_pct(1.0 - f_res.ed_fidelity, f_res.ed_fidelity_err) if f_res else 'N/A'):<22} "
        f"{(f_pct(1.0 - s_res.ed_fidelity, s_res.ed_fidelity_err) if s_res else 'N/A'):<22}",
        f"{'Leakage Fraction of Infidelity:':<34} {f_pct(l_res.leakage_fraction, l_res.leakage_fraction_err):<22} "
        f"{(f_pct(f_res.leakage_fraction, f_res.leakage_fraction_err) if f_res else 'N/A'):<22} "
        f"{(f_pct(s_res.leakage_fraction, s_res.leakage_fraction_err) if s_res else 'N/A'):<22}",
        "-" * 88,
        "Model Fit Parameters (per-subspace T_inf recorded in JSON):",
        f"{'Initial Pop T_0:':<34} {f_val(l_res.t0, l_res.t0_err):<22} "
        f"{(f_val(f_res.t0, f_res.t0_err) if f_res else 'N/A'):<22} "
        f"{(f_val(s_res.t0, s_res.t0_err) if s_res else 'N/A'):<22}",
        f"{'Decay Parameter lambda:':<34} {f_val(l_res.lambda_, l_res.lambda_err):<22} "
        f"{(f_val(f_res.lambda_, f_res.lambda_err) if f_res else 'N/A'):<22} "
        f"{(f_val(s_res.lambda_, s_res.lambda_err) if s_res else 'N/A'):<22}",
        f"{'Polarization Contrast b:':<34} {f_val(l_res.contrast, l_res.contrast_err):<22} "
        f"{(f_val(f_res.contrast, f_res.contrast_err) if f_res else 'N/A'):<22} "
        f"{(f_val(s_res.contrast, s_res.contrast_err) if s_res else 'N/A'):<22}",
        f"{'Survival Parameter p:':<34} {f_val(l_res.p, l_res.p_err):<22} "
        f"{(f_val(f_res.p, f_res.p_err) if f_res else 'N/A'):<22} "
        f"{(f_val(s_res.p, s_res.p_err) if s_res else 'N/A'):<22}",
        f"{'Reduced Chi-squared (chi2/dof):':<34} "
        f"{f'{l_res.reduced_chi2:.3f} ({l_res.chi2:.2f}/{l_res.dof})':<22} "
        f"{(f'{f_res.reduced_chi2:.3f} ({f_res.chi2:.2f}/{f_res.dof})' if f_res else 'N/A'):<22} "
        f"{(f'{s_res.reduced_chi2:.3f} ({s_res.chi2:.2f}/{s_res.dof})' if s_res else 'N/A'):<22}",
        "=" * 88,
    ]
    # The extra column is defined only for unconditional fidelity/error.
    # Do not average conditional fidelities or unrelated nuisance parameters.
    for i, line in enumerate(txt_lines):
        if line.startswith("Metric"):
            txt_lines[i] = f"{line:<103} {'3-block average':<22}"
        elif line.startswith("Total Fidelity F_6:"):
            value = f_pct(average["fidelity"], average["fidelity_err"]) if average else "N/A"
            txt_lines[i] = f"{line:<103} {value:<22}"
        elif line.startswith("Total Infidelity r_6:"):
            value = f_pct(average["infidelity"], average["infidelity_err"]) if average else "N/A"
            txt_lines[i] = f"{line:<103} {value:<22}"
        elif line in ("="*88, "-"*88):
            txt_lines[i] = line[0]*126
    txt_lines += [
        "3-block average: arithmetic mean of the three non-post-selected per-Clifford fidelities/errors.",
        "Statistical uncertainty: sqrt(sigma_logical^2 + sigma_first^2 + sigma_second^2) / 3.",
        "Assumes independent block fits; shared systematic uncertainties are not included.",
        "QEC error-per-Clifford slopes and uncertainties: results/rb_qec_results.txt.",
    ]
    txt_content = "\n".join(line.rstrip() for line in txt_lines) + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt_content)

    return json_path, txt_path
