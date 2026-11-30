"""Analysis of logical single-qubit T gate calibration and process fidelity measurements."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import h5py

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import RESULTS_DIR
from src.data.loader import load_experiment


def wilson_score_interval(successes: int, trials: int, z: float = 1.0) -> Tuple[float, float]:
    """Calculate Wilson score confidence interval for binomial proportion p = successes / trials.

    Based on standard Wilson score formula matching ARTIQ lab implementation:
      denominator = 1 + z^2 / n
      center = (p + z^2 / (2n)) / denominator
      spread = (z / denominator) * sqrt(p(1-p)/n + z^2/(4n^2))
      lower = center - spread
      upper = center + spread

    Args:
        successes: Number of success ("bright" target) events k.
        trials: Total number of trials n.
        z: Confidence coefficient (default 1.0 for 1-sigma / 68.27% confidence interval).

    Returns:
        Tuple (lower, upper) representing the asymmetric bounds on p.
    """
    if trials <= 0:
        return 0.0, 1.0
    p = successes / trials
    n = trials
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    spread = (z / denom) * np.sqrt(p * (1.0 - p) / n + (z**2) / (4.0 * (n**2)))
    return float(np.clip(center - spread, 0.0, 1.0)), float(np.clip(center + spread, 0.0, 1.0))


@dataclass
class TGateSubspaceResult:
    """Fidelity results for a single subspace manifold."""

    name: str  # "logical", "first_order", "second_order", "error_detected"
    manifold_code: int  # 0: logical, 1: 1st-order, 2: 2nd-order, -1: error-detected
    n_bright: int  # Number of "bright" / target returned events
    n_trials: int  # Number of valid trials evaluated
    f_state: float  # Average state fidelity F_avg across cardinal states
    f_state_err_minus: float  # Wilson score lower uncertainty (F_avg - lower)
    f_state_err_plus: float  # Wilson score upper uncertainty (upper - F_avg)
    f_process: float  # Single-qubit process fidelity F_pro = (3 * F_avg - 1) / 2
    f_process_err_minus: float  # Propagated Wilson lower uncertainty on F_pro (1.5 * f_state_err_minus)
    f_process_err_plus: float  # Propagated Wilson upper uncertainty on F_pro (1.5 * f_state_err_plus)
    f_process_err: float  # Symmetrized uncertainty
    n_partner: int = 0  # Number of bit-flip partner events
    n_erasure: int = 0  # Number of erasure events
    cardinal_fidelities: Optional[np.ndarray] = None
    cardinal_errors: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to serializable dict."""
        d = {
            "name": self.name,
            "manifold_code": int(self.manifold_code),
            "n_bright": int(self.n_bright),
            "n_trials": int(self.n_trials),
            "n_partner": int(self.n_partner),
            "n_erasure": int(self.n_erasure),
            "f_state": float(self.f_state),
            "f_state_err_minus": float(self.f_state_err_minus),
            "f_state_err_plus": float(self.f_state_err_plus),
            "f_process": float(self.f_process),
            "f_process_err_minus": float(self.f_process_err_minus),
            "f_process_err_plus": float(self.f_process_err_plus),
            "f_process_err": float(self.f_process_err),
        }
        if self.cardinal_fidelities is not None:
            d["cardinal_fidelities"] = [float(v) for v in self.cardinal_fidelities]
        if self.cardinal_errors is not None:
            d["cardinal_errors"] = [float(v) for v in self.cardinal_errors]
        return d


@dataclass
class TGateCalibrationResult:
    """Results from logical single-qubit T gate calibration experiment."""

    rid: int
    gate_name: str = "T"
    subspaces: Dict[str, TGateSubspaceResult] = field(default_factory=dict)
    average_subspaces: Optional[TGateSubspaceResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert complete calibration result to serializable dict."""
        return {
            "rid": int(self.rid),
            "gate_name": self.gate_name,
            "subspaces": {k: v.to_dict() for k, v in self.subspaces.items()},
            "average_subspaces": self.average_subspaces.to_dict() if self.average_subspaces else None,
        }


def analyze_t_gate_calibration(
    rid: int = 111199,
    h5_path: Optional[Union[str, Path]] = None,
    z_score: float = 1.0,
) -> TGateCalibrationResult:
    """Load and analyze logical single-qubit T gate calibration data.

    Calculates total number of bright events, number of trials, average state fidelity F_avg,
    and process fidelity F_pro = (3 * F_avg - 1) / 2 with asymmetric Wilson score interval
    uncertainties across:
      1. Logical subspace (|0_L>, |1_L> = m = +-5/2, raw)
      2. 1st-order error subspace (m = +-3/2, raw)
      3. 2nd-order error subspace (m = +-1/2, raw)
      4. Error-detected logical subspace (m = +-5/2, erasures excluded)
      5. Average over the three raw subspaces
    """
    run = None
    if h5_path is None:
        run = load_experiment(rid)
        h5_path = run.file_path

    with h5py.File(h5_path, "r") as f:
        datasets = f["datasets"]
        prefix = f"ndscan.rid_{rid}"
        points_prefix = f"{prefix}.points"

        axis_1 = datasets[f"{points_prefix}.axis_1"][()]

        # Extract trials per point
        trials_per_point = 100
        if run is not None and "gate_process.RBQECGateProcess.trials" in run.params:
            trials_per_point = int(run.params["gate_process.RBQECGateProcess.trials"])

        targets = {0: "m52", 1: "m32", 2: "m12"}
        partners = {0: "p52", 1: "p32", 2: "p12"}
        subspace_names = {0: "logical", 1: "first_order", 2: "second_order"}

        subspaces: Dict[str, TGateSubspaceResult] = {}
        total_bright_all = 0
        total_trials_all = 0

        for q, name in subspace_names.items():
            mask = (axis_1 == q)
            t_ch = datasets[f"{points_prefix}.channel_Lvl_{targets[q]}"][mask]
            p_ch = datasets[f"{points_prefix}.channel_Lvl_{partners[q]}"][mask]
            s_ch = datasets[f"{points_prefix}.channel_Lvl_S"][mask]

            k_target = np.round(t_ch * trials_per_point).astype(int)
            k_partner = np.round(p_ch * trials_per_point).astype(int)
            k_erasure = np.round(s_ch * trials_per_point).astype(int)

            n_trials = int(len(k_target) * trials_per_point)
            n_bright = int(np.sum(k_target))
            n_partner = int(np.sum(k_partner))
            n_erasure = int(np.sum(k_erasure))

            total_bright_all += n_bright
            total_trials_all += n_trials

            p = n_bright / n_trials
            p_lo, p_hi = wilson_score_interval(n_bright, n_trials, z=z_score)
            p_err_minus = float(p - p_lo)
            p_err_plus = float(p_hi - p)

            f_pro = float((3.0 * p - 1.0) / 2.0)
            f_pro_lo = float((3.0 * p_lo - 1.0) / 2.0)
            f_pro_hi = float((3.0 * p_hi - 1.0) / 2.0)
            f_pro_minus = float(f_pro - f_pro_lo)
            f_pro_plus = float(f_pro_hi - f_pro)
            f_pro_err = float((f_pro_minus + f_pro_plus) / 2.0)

            subspaces[name] = TGateSubspaceResult(
                name=name,
                manifold_code=q,
                n_bright=n_bright,
                n_trials=n_trials,
                f_state=p,
                f_state_err_minus=p_err_minus,
                f_state_err_plus=p_err_plus,
                f_process=f_pro,
                f_process_err_minus=f_pro_minus,
                f_process_err_plus=f_pro_plus,
                f_process_err=f_pro_err,
                n_partner=n_partner,
                n_erasure=n_erasure,
                cardinal_fidelities=t_ch,
            )

        # 4. Error-detected / erasure-converted case for logical subspace (q=0)
        log_res = subspaces["logical"]
        n_post_trials = log_res.n_bright + log_res.n_partner  # 1194 trials
        n_post_bright = log_res.n_bright  # 1191 events
        p_post = n_post_bright / n_post_trials
        p_post_lo, p_post_hi = wilson_score_interval(n_post_bright, n_post_trials, z=z_score)
        p_post_minus = float(p_post - p_post_lo)
        p_post_plus = float(p_post_hi - p_post)

        f_pro_post = float((3.0 * p_post - 1.0) / 2.0)
        f_pro_post_lo = float((3.0 * p_post_lo - 1.0) / 2.0)
        f_pro_post_hi = float((3.0 * p_post_hi - 1.0) / 2.0)
        f_pro_post_minus = float(f_pro_post - f_pro_post_lo)
        f_pro_post_plus = float(f_pro_post_hi - f_pro_post)
        f_pro_post_err = float((f_pro_post_minus + f_pro_post_plus) / 2.0)

        subspaces["error_detected"] = TGateSubspaceResult(
            name="error_detected",
            manifold_code=-1,
            n_bright=n_post_bright,
            n_trials=n_post_trials,
            f_state=p_post,
            f_state_err_minus=p_post_minus,
            f_state_err_plus=p_post_plus,
            f_process=f_pro_post,
            f_process_err_minus=f_pro_post_minus,
            f_process_err_plus=f_pro_post_plus,
            f_process_err=f_pro_post_err,
            n_partner=log_res.n_partner,
            n_erasure=0,
        )

        # 5. Average over the three raw subspaces
        p_avg_all = total_bright_all / total_trials_all
        p_all_lo, p_all_hi = wilson_score_interval(total_bright_all, total_trials_all, z=z_score)
        p_all_minus = float(p_avg_all - p_all_lo)
        p_all_plus = float(p_all_hi - p_avg_all)

        f_pro_all = float((3.0 * p_avg_all - 1.0) / 2.0)
        f_pro_all_lo = float((3.0 * p_all_lo - 1.0) / 2.0)
        f_pro_all_hi = float((3.0 * p_all_hi - 1.0) / 2.0)
        f_pro_all_minus = float(f_pro_all - f_pro_all_lo)
        f_pro_all_plus = float(f_pro_all_hi - f_pro_all)
        f_pro_all_err = float((f_pro_all_minus + f_pro_all_plus) / 2.0)

        average_subspaces = TGateSubspaceResult(
            name="average_3_subspaces",
            manifold_code=-99,
            n_bright=total_bright_all,
            n_trials=total_trials_all,
            f_state=p_avg_all,
            f_state_err_minus=p_all_minus,
            f_state_err_plus=p_all_plus,
            f_process=f_pro_all,
            f_process_err_minus=f_pro_all_minus,
            f_process_err_plus=f_pro_all_plus,
            f_process_err=f_pro_all_err,
            n_partner=int(sum(subspaces[s].n_partner for s in ["logical", "first_order", "second_order"])),
            n_erasure=int(sum(subspaces[s].n_erasure for s in ["logical", "first_order", "second_order"])),
        )

        return TGateCalibrationResult(
            rid=rid,
            gate_name="T",
            subspaces=subspaces,
            average_subspaces=average_subspaces,
        )


def save_t_gate_results(
    result: TGateCalibrationResult,
    json_path: Optional[Union[str, Path]] = None,
    txt_path: Optional[Union[str, Path]] = None,
) -> None:
    """Save T gate process fidelity analysis results to JSON and human-readable text."""
    if json_path is None:
        json_path = RESULTS_DIR / "t_gate_results.json"
    if txt_path is None:
        txt_path = RESULTS_DIR / "t_gate_results.txt"

    json_path = Path(json_path)
    txt_path = Path(txt_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.parent.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)

    lines = [
        "=" * 100,
        f"LOGICAL SINGLE-QUBIT T GATE CALIBRATION & AVERAGE GATE FIDELITY (RID {result.rid})",
        "=" * 100,
        f"Gate: {result.gate_name} (balanced)",
        f"Primary Metric: Average Gate Fidelity F_avg (State Fidelity across cardinal basis states)",
        f"Secondary Metric: Process Fidelity F_pro = (3 * F_avg - 1) / 2",
        f"Analysis Method: Wilson Score Interval (1-sigma / 68.3% confidence level)",
        "",
        "SUMMARY BY SUBSPACE MANIFOLD:",
        "-" * 100,
        f"{'Subspace':<24} | {'Bright':<8} | {'Trials':<8} | {'Average Gate Fidelity':<28} | {'Process Fidelity':<24}",
        "-" * 100,
    ]

    for key, label in [
        ("logical", "Logical (raw)"),
        ("first_order", "1st-order error (raw)"),
        ("second_order", "2nd-order error (raw)"),
        ("error_detected", "Error detected (logical)"),
    ]:
        if key in result.subspaces:
            res = result.subspaces[key]
            f_st_str = f"{res.f_state*100:.3f}% (-{res.f_state_err_minus*100:.3f}%, +{res.f_state_err_plus*100:.3f}%)"
            f_pr_str = f"{res.f_process*100:.3f}% (-{res.f_process_err_minus*100:.3f}%, +{res.f_process_err_plus*100:.3f}%)"
            lines.append(
                f"{label:<24} | {res.n_bright:<8} | {res.n_trials:<8} | {f_st_str:<28} | {f_pr_str:<24}"
            )

    lines.append("-" * 100)
    if result.average_subspaces is not None:
        avg = result.average_subspaces
        f_st_str = f"{avg.f_state*100:.3f}% (-{avg.f_state_err_minus*100:.3f}%, +{avg.f_state_err_plus*100:.3f}%)"
        f_pr_str = f"{avg.f_process*100:.3f}% (-{avg.f_process_err_minus*100:.3f}%, +{avg.f_process_err_plus*100:.3f}%)"
        lines.extend([
            f"{'Average (3 subspaces)':<24} | {avg.n_bright:<8} | {avg.n_trials:<8} | {f_st_str:<28} | {f_pr_str:<24}",
            "-" * 100,
            "",
            "DETAILED RESULTS & UNCERTAINTIES:",
            f"1. Logical Subspace (|0_L>, |1_L> = m = +-5/2, raw):",
            f"   - Bright events:         {result.subspaces['logical'].n_bright} / {result.subspaces['logical'].n_trials}",
            f"   - Partner / error:       {result.subspaces['logical'].n_partner}",
            f"   - Erasure events:        {result.subspaces['logical'].n_erasure}",
            f"   - Average gate fidelity: {result.subspaces['logical'].f_state:.6f} (-{result.subspaces['logical'].f_state_err_minus:.6f}, +{result.subspaces['logical'].f_state_err_plus:.6f})",
            f"   - Process fidelity:      {result.subspaces['logical'].f_process:.6f} (-{result.subspaces['logical'].f_process_err_minus:.6f}, +{result.subspaces['logical'].f_process_err_plus:.6f})",
            "",
            f"2. 1st-Order Error Subspace (m = +-3/2, raw):",
            f"   - Bright events:         {result.subspaces['first_order'].n_bright} / {result.subspaces['first_order'].n_trials}",
            f"   - Partner / error:       {result.subspaces['first_order'].n_partner}",
            f"   - Erasure events:        {result.subspaces['first_order'].n_erasure}",
            f"   - Average gate fidelity: {result.subspaces['first_order'].f_state:.6f} (-{result.subspaces['first_order'].f_state_err_minus:.6f}, +{result.subspaces['first_order'].f_state_err_plus:.6f})",
            f"   - Process fidelity:      {result.subspaces['first_order'].f_process:.6f} (-{result.subspaces['first_order'].f_process_err_minus:.6f}, +{result.subspaces['first_order'].f_process_err_plus:.6f})",
            "",
            f"3. 2nd-Order Error Subspace (m = +-1/2, raw):",
            f"   - Bright events:         {result.subspaces['second_order'].n_bright} / {result.subspaces['second_order'].n_trials}",
            f"   - Partner / error:       {result.subspaces['second_order'].n_partner}",
            f"   - Erasure events:        {result.subspaces['second_order'].n_erasure}",
            f"   - Average gate fidelity: {result.subspaces['second_order'].f_state:.6f} (-{result.subspaces['second_order'].f_state_err_minus:.6f}, +{result.subspaces['second_order'].f_state_err_plus:.6f})",
            f"   - Process fidelity:      {result.subspaces['second_order'].f_process:.6f} (-{result.subspaces['second_order'].f_process_err_minus:.6f}, +{result.subspaces['second_order'].f_process_err_plus:.6f})",
            "",
            f"4. Error-Detected Logical Subspace (Erasure converted, m = +-5/2):",
            f"   - Bright events:         {result.subspaces['error_detected'].n_bright} / {result.subspaces['error_detected'].n_trials}",
            f"   - Partner / error:       {result.subspaces['error_detected'].n_partner}",
            f"   - Excluded erasures:     {result.subspaces['logical'].n_erasure}",
            f"   - Average gate fidelity: {result.subspaces['error_detected'].f_state:.6f} (-{result.subspaces['error_detected'].f_state_err_minus:.6f}, +{result.subspaces['error_detected'].f_state_err_plus:.6f})",
            f"   - Process fidelity:      {result.subspaces['error_detected'].f_process:.6f} (-{result.subspaces['error_detected'].f_process_err_minus:.6f}, +{result.subspaces['error_detected'].f_process_err_plus:.6f})",
            "",
            f"5. Average Across All Three Subspaces (without erasure conversion):",
            f"   - Total bright:          {avg.n_bright} / {avg.n_trials}",
            f"   - Average gate fidelity: {avg.f_state:.6f} (-{avg.f_state_err_minus:.6f}, +{avg.f_state_err_plus:.6f})",
            f"   - Process fidelity:      {avg.f_process:.6f} (-{avg.f_process_err_minus:.6f}, +{avg.f_process_err_plus:.6f})",
        ])

    lines.append("=" * 100)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
