"""SPAM error and erasure analysis for single- and two-ion experiments.

Analyzes experimental SPAM and erasure detection data from ErasureSPAMTestingND:
  - RID 110392 (1 ion, single-ion SPAM and erasure testing)

Extracts:
  1. Erasure detection efficiency on non-computational erasure states (true positive rate).
  2. Qubit state rejection / false erasure rate on computational states (false positive rate).
  3. Conditional SPAM fidelity and error rates (given non-erasure).
  4. End-to-end (unconditional) SPAM fidelity.
  5. Comparisons across motional / magnetic sublevel pairs |m_J| in {1/2, 3/2, 5/2}.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union
import numpy as np
from scipy.stats import beta

from src.data.ndscan_parser import NDScanRun

# The three qubit subspace encodings: |m_J| -> list of (qubit_state, dark_state)
# where qubit_state is deshelved (measured as bright) and dark_state remains shelved (dark).
QUBIT_PAIRS: Dict[str, List[Tuple[int, int]]] = {
    "1/2": [(2, 3), (3, 2)],
    "3/2": [(1, 4), (4, 1)],
    "5/2": [(0, 5), (5, 0)],
}


def clopper_pearson_interval(
    k: int, n: int, confidence: float = 0.6827
) -> Tuple[float, float, float]:
    """Compute Clopper-Pearson exact confidence interval and half-width for k successes in n trials."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    k = max(0, min(int(round(k)), n))
    alpha = 1.0 - confidence
    lo = float(beta.ppf(alpha / 2.0, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k)) if k < n else 1.0
    val = k / n
    err = (hi - lo) / 2.0
    return val, err, err


def clopper_pearson_upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """Compute one-sided Clopper-Pearson upper bound for k successes in n trials."""
    if n <= 0:
        return 1.0
    k = max(0, min(int(round(k)), n))
    alpha = 1.0 - confidence
    if k == 0:
        # Standard analytic 1 - alpha**(1/n) ~ 3/n for alpha=0.05
        return float(1.0 - alpha ** (1.0 / n))
    return float(beta.ppf(confidence, k + 1, n - k))


@dataclass
class QubitPairMetrics:
    """SPAM and erasure metrics for a specific |m_J| qubit encoding pair."""

    mj_str: str  # "1/2", "3/2", or "5/2"
    mj_val: float

    # Erasure state metrics (states outside computational subspace)
    erasure_tested_trials: int
    erasure_detected_count: int
    erasure_missed_count: int
    erasure_detection_rate: float
    erasure_detection_rate_err: float
    erasure_missed_rate: float
    erasure_missed_rate_upper_95: float

    # Qubit false erasure / rejection metrics (trials within computational subspace)
    bright_trials: int
    bright_false_erasure_count: int
    bright_false_erasure_rate: float
    bright_false_erasure_rate_err: float

    dark_trials: int
    dark_false_erasure_count: int
    dark_false_erasure_rate: float
    dark_false_erasure_rate_err: float

    mean_false_erasure_rate: float
    mean_false_erasure_rate_err: float

    # Conditional SPAM metrics (conditioned on passing erasure detection)
    bright_accepted_trials: int
    bright_correct_count: int  # all ions bright
    bright_conditional_fidelity: float
    bright_conditional_fidelity_err: float
    bright_conditional_error: float
    bright_conditional_error_err: float

    dark_accepted_trials: int
    dark_correct_count: int  # all ions dark
    dark_conditional_fidelity: float
    dark_conditional_fidelity_err: float
    dark_conditional_error: float
    dark_conditional_error_err: float

    mean_conditional_fidelity: float
    mean_conditional_fidelity_err: float
    mean_conditional_error: float
    mean_conditional_error_err: float

    # Single-ion error rates (derived from P_avg)
    single_ion_bright_error: float
    single_ion_bright_error_err: float
    single_ion_dark_error: float
    single_ion_dark_error_err: float
    single_ion_mean_error: float
    single_ion_mean_error_err: float

    # Raw SPAM error (counting all erasure detections as bright)
    bright_raw_error: float
    bright_raw_error_err: float
    dark_raw_error: float
    dark_raw_error_err: float

    # Unconditional (end-to-end) SPAM fidelity without postselection
    bright_unconditional_fidelity: float
    bright_unconditional_fidelity_err: float
    dark_unconditional_fidelity: float
    dark_unconditional_fidelity_err: float
    mean_unconditional_fidelity: float
    mean_unconditional_fidelity_err: float


@dataclass
class ErasureSPAMResult:
    """Comprehensive SPAM error and erasure analysis result for a single experiment."""

    rid: int
    num_ions: int
    trials_per_point: int
    total_raw_points: int

    # Overall pooled erasure detection efficiency across all 24 erasure conditions
    total_erasure_trials: int
    total_erasure_detected: int
    total_erasure_missed: int
    overall_erasure_detection_rate: float
    overall_erasure_detection_rate_err: float
    overall_erasure_missed_rate: float
    overall_erasure_missed_rate_upper_95: float

    # Overall pooled false erasure rate across all 12 qubit conditions
    total_qubit_trials: int
    total_qubit_false_erasures: int
    overall_false_erasure_rate: float
    overall_false_erasure_rate_err: float

    # Overall pooled conditional SPAM fidelity
    overall_conditional_fidelity: float
    overall_conditional_fidelity_err: float
    overall_conditional_error: float
    overall_conditional_error_err: float

    # Overall pooled unconditional SPAM fidelity
    overall_unconditional_fidelity: float
    overall_unconditional_fidelity_err: float

    # Breakdown by |m_J| pair ("1/2", "3/2", "5/2")
    by_pair: Dict[str, QubitPairMetrics]

    # Full raw point records
    points: List[Dict[str, Union[int, float, str]]]


def analyze_spam_erasure(run: NDScanRun) -> ErasureSPAMResult:
    """Analyze SPAM error and erasure testing results from an ErasureSPAMTestingND run."""
    rid = run.rid
    num_ions = int(
        float(run.params.get("readout_erasures.ErasureSPAMTesting.num_ions", 2.0))
    )
    trials_per_point = int(
        float(run.params.get("readout_erasures.ErasureSPAMTesting.trials", 10000.0))
    )

    if "readout_erasures.ErasureSPAMTesting.qubit_state" in run.axes:
        q_arr = np.array(run.axes["readout_erasures.ErasureSPAMTesting.qubit_state"], dtype=int)
    elif "readout_erasures.ErasureSPAMTesting.qubit_state" in run.raw_axes:
        q_arr = np.array(run.raw_axes["readout_erasures.ErasureSPAMTesting.qubit_state"], dtype=int)
    elif "axis_1" in run.axes or "axis_1" in run.raw_axes:
        q_arr = np.array(run.raw_axes.get("axis_0", run.axes["axis_0"]), dtype=int)
    else:
        q_val = int(float(run.params.get("readout_erasures.ErasureSPAMTesting.qubit_state", 0)))
        p_len = len(run.axes.get("axis_0", run.raw_axes.get("axis_0", [])))
        q_arr = np.full(p_len, q_val, dtype=int)

    if "readout_erasures.ErasureSPAMTesting.prepared_state" in run.axes:
        p_arr = np.array(run.axes["readout_erasures.ErasureSPAMTesting.prepared_state"], dtype=int)
    elif "readout_erasures.ErasureSPAMTesting.prepared_state" in run.raw_axes:
        p_arr = np.array(run.raw_axes["readout_erasures.ErasureSPAMTesting.prepared_state"], dtype=int)
    elif "axis_1" in run.axes or "axis_1" in run.raw_axes:
        p_arr = np.array(run.raw_axes.get("axis_1", run.axes["axis_1"]), dtype=int)
    else:
        p_arr = np.array(run.raw_axes.get("axis_0", run.axes["axis_0"]), dtype=int)
    num_points = len(q_arr)

    erasure_arr = np.array(
        run.raw_channels.get("Erasure", run.channels["Erasure"]), dtype=float
    )
    p_avg_arr = np.array(
        run.raw_channels.get("P_avg", run.channels["P_avg"]), dtype=float
    )
    p0_arr = np.array(
        run.raw_channels.get("P_0", run.channels.get("P_0", np.zeros(num_points))),
        dtype=float,
    )
    p1_arr = np.array(
        run.raw_channels.get("P_1", run.channels.get("P_1", np.zeros(num_points))),
        dtype=float,
    )
    p2_arr = np.array(
        run.raw_channels.get("P_2", run.channels.get("P_2", np.zeros(num_points))),
        dtype=float,
    )

    point_records = []

    for i in range(num_points):
        q = int(q_arr[i])
        p = int(p_arr[i])
        e = float(erasure_arr[i])
        n_erase = int(round(e * trials_per_point))
        n_acc = trials_per_point - n_erase

        if p == q:
            role = "qubit_bright"
        elif p == 5 - q:
            role = "qubit_dark"
        else:
            role = "erasure_state"

        rec = {
            "qubit_state": q,
            "prepared_state": p,
            "role": role,
            "n_trials": trials_per_point,
            "n_erased": n_erase,
            "n_accepted": n_acc,
            "erasure_fraction": e,
            "p_avg": float(p_avg_arr[i]) if not np.isnan(p_avg_arr[i]) else None,
            "p_0": float(p0_arr[i]) if not np.isnan(p0_arr[i]) else None,
            "p_1": float(p1_arr[i]) if not np.isnan(p1_arr[i]) else None,
            "p_2": float(p2_arr[i]) if not np.isnan(p2_arr[i]) else None,
        }
        point_records.append(rec)

    # Analyze by |m_J| pair
    by_pair: Dict[str, QubitPairMetrics] = {}

    tot_erasure_trials_all = 0
    tot_erasure_detected_all = 0
    tot_qubit_trials_all = 0
    tot_qubit_false_erasures_all = 0

    tot_cond_trials_all = 0
    tot_cond_correct_all = 0
    tot_uncond_correct_all = 0

    for mj_str, encs in QUBIT_PAIRS.items():
        mj_val = float(mj_str.split("/")[0]) / float(mj_str.split("/")[1])

        # Accumulators for this pair
        e_trials_pair = 0
        e_detected_pair = 0

        br_trials_pair = 0
        br_false_erase_pair = 0
        br_acc_pair = 0
        br_correct_pair = 0
        br_single_err_sum = 0.0

        dk_trials_pair = 0
        dk_false_erase_pair = 0
        dk_acc_pair = 0
        dk_correct_pair = 0
        dk_single_err_sum = 0.0
        br_pts_count = 0
        dk_pts_count = 0

        for q, dark_state in encs:
            # 1. Erasure states (p != q and p != dark_state)
            e_idx = np.where((q_arr == q) & (p_arr != q) & (p_arr != dark_state))[0]
            for idx in e_idx:
                e_val = erasure_arr[idx]
                n_e = int(round(e_val * trials_per_point))
                e_trials_pair += trials_per_point
                e_detected_pair += n_e

            # 2. Bright state (p == q)
            br_idx = np.where((q_arr == q) & (p_arr == q))[0]
            for idx_br in br_idx:
                e_br = erasure_arr[idx_br]
                n_erase_br = int(round(e_br * trials_per_point))
                n_acc_br = trials_per_point - n_erase_br
                br_trials_pair += trials_per_point
                br_false_erase_pair += n_erase_br
                br_acc_pair += n_acc_br

                if num_ions == 2:
                    n_correct_br = int(round(p2_arr[idx_br] * n_acc_br))
                    single_err_br = 1.0 - float(p_avg_arr[idx_br])
                else:
                    n_correct_br = (
                        int(round(p1_arr[idx_br] * n_acc_br))
                        if not np.isnan(p1_arr[idx_br])
                        else int(round(p_avg_arr[idx_br] * n_acc_br))
                    )
                    single_err_br = 1.0 - float(p_avg_arr[idx_br])

                br_correct_pair += n_correct_br
                br_single_err_sum += single_err_br
                br_pts_count += 1

            # 3. Dark state (p == dark_state)
            dk_idx = np.where((q_arr == q) & (p_arr == dark_state))[0]
            for idx_dk in dk_idx:
                e_dk = erasure_arr[idx_dk]
                n_erase_dk = int(round(e_dk * trials_per_point))
                n_acc_dk = trials_per_point - n_erase_dk
                dk_trials_pair += trials_per_point
                dk_false_erase_pair += n_erase_dk
                dk_acc_pair += n_acc_dk

                n_correct_dk = int(round(p0_arr[idx_dk] * n_acc_dk))
                single_err_dk = float(p_avg_arr[idx_dk])

                dk_correct_pair += n_correct_dk
                dk_single_err_sum += single_err_dk
                dk_pts_count += 1

        # Skip pairs absent from this acquisition (e.g. the 1-ion and sideband-cooled runs).
        if br_pts_count == 0 and dk_pts_count == 0 and e_trials_pair == 0:
            continue

        # Compute pair metrics
        e_missed_pair = e_trials_pair - e_detected_pair
        e_det_rate, e_det_rate_err, _ = clopper_pearson_interval(
            e_detected_pair, e_trials_pair
        )
        e_missed_rate = e_missed_pair / e_trials_pair if e_trials_pair > 0 else 0.0
        e_missed_upper_95 = clopper_pearson_upper_bound(
            e_missed_pair, e_trials_pair, 0.95
        )

        br_fe_rate, br_fe_rate_err, _ = clopper_pearson_interval(
            br_false_erase_pair, br_trials_pair
        )
        dk_fe_rate, dk_fe_rate_err, _ = clopper_pearson_interval(
            dk_false_erase_pair, dk_trials_pair
        )
        mean_fe_rate = (br_fe_rate + dk_fe_rate) / 2.0
        mean_fe_rate_err = 0.5 * np.sqrt(br_fe_rate_err**2 + dk_fe_rate_err**2)

        # Conditional fidelities
        br_cond_fid, br_cond_fid_err, _ = clopper_pearson_interval(
            br_correct_pair, br_acc_pair
        )
        br_cond_err = 1.0 - br_cond_fid
        br_cond_err_err = br_cond_fid_err

        dk_cond_fid, dk_cond_fid_err, _ = clopper_pearson_interval(
            dk_correct_pair, dk_acc_pair
        )
        dk_cond_err = 1.0 - dk_cond_fid
        dk_cond_err_err = dk_cond_fid_err

        mean_cond_fid = (br_cond_fid + dk_cond_fid) / 2.0
        mean_cond_fid_err = 0.5 * np.sqrt(br_cond_fid_err**2 + dk_cond_fid_err**2)
        mean_cond_err = 1.0 - mean_cond_fid
        mean_cond_err_err = mean_cond_fid_err

        # Single ion errors
        single_br_err = br_single_err_sum / br_pts_count if br_pts_count > 0 else 0.0
        single_br_err_err = (
            clopper_pearson_interval(
                int(round(single_br_err * br_acc_pair * num_ions)),
                br_acc_pair * num_ions,
            )[1]
            if br_acc_pair > 0
            else 0.0
        )
        single_dk_err = dk_single_err_sum / dk_pts_count if dk_pts_count > 0 else 0.0
        single_dk_err_err = (
            clopper_pearson_interval(
                int(round(single_dk_err * dk_acc_pair * num_ions)),
                dk_acc_pair * num_ions,
            )[1]
            if dk_acc_pair > 0
            else 0.0
        )
        single_mean_err = (single_br_err + single_dk_err) / 2.0
        single_mean_err_err = 0.5 * np.sqrt(single_br_err_err**2 + single_dk_err_err**2)

        # Raw SPAM errors (counting all erasure errors as bright)
        # For bright: only accepted trials measured dark are errors
        raw_br_err_count = br_acc_pair - br_correct_pair
        br_raw_err, br_raw_err_err, _ = clopper_pearson_interval(
            raw_br_err_count, br_trials_pair
        )

        # For dark: all erasure detections (bright) plus accepted trials measured bright are errors
        raw_dk_err_count = dk_trials_pair - dk_correct_pair
        dk_raw_err, dk_raw_err_err, _ = clopper_pearson_interval(
            raw_dk_err_count, dk_trials_pair
        )

        # Unconditional fidelities
        br_uncond_fid, br_uncond_fid_err, _ = clopper_pearson_interval(
            br_correct_pair, br_trials_pair
        )
        dk_uncond_fid, dk_uncond_fid_err, _ = clopper_pearson_interval(
            dk_correct_pair, dk_trials_pair
        )
        mean_uncond_fid = (br_uncond_fid + dk_uncond_fid) / 2.0
        mean_uncond_fid_err = 0.5 * np.sqrt(br_uncond_fid_err**2 + dk_uncond_fid_err**2)

        pair_metric = QubitPairMetrics(
            mj_str=mj_str,
            mj_val=mj_val,
            erasure_tested_trials=e_trials_pair,
            erasure_detected_count=e_detected_pair,
            erasure_missed_count=e_missed_pair,
            erasure_detection_rate=e_det_rate,
            erasure_detection_rate_err=e_det_rate_err,
            erasure_missed_rate=e_missed_rate,
            erasure_missed_rate_upper_95=e_missed_upper_95,
            bright_trials=br_trials_pair,
            bright_false_erasure_count=br_false_erase_pair,
            bright_false_erasure_rate=br_fe_rate,
            bright_false_erasure_rate_err=br_fe_rate_err,
            dark_trials=dk_trials_pair,
            dark_false_erasure_count=dk_false_erase_pair,
            dark_false_erasure_rate=dk_fe_rate,
            dark_false_erasure_rate_err=dk_fe_rate_err,
            mean_false_erasure_rate=mean_fe_rate,
            mean_false_erasure_rate_err=mean_fe_rate_err,
            bright_accepted_trials=br_acc_pair,
            bright_correct_count=br_correct_pair,
            bright_conditional_fidelity=br_cond_fid,
            bright_conditional_fidelity_err=br_cond_fid_err,
            bright_conditional_error=br_cond_err,
            bright_conditional_error_err=br_cond_err_err,
            dark_accepted_trials=dk_acc_pair,
            dark_correct_count=dk_correct_pair,
            dark_conditional_fidelity=dk_cond_fid,
            dark_conditional_fidelity_err=dk_cond_fid_err,
            dark_conditional_error=dk_cond_err,
            dark_conditional_error_err=dk_cond_err_err,
            mean_conditional_fidelity=mean_cond_fid,
            mean_conditional_fidelity_err=mean_cond_fid_err,
            mean_conditional_error=mean_cond_err,
            mean_conditional_error_err=mean_cond_err_err,
            single_ion_bright_error=single_br_err,
            single_ion_bright_error_err=single_br_err_err,
            single_ion_dark_error=single_dk_err,
            single_ion_dark_error_err=single_dk_err_err,
            single_ion_mean_error=single_mean_err,
            single_ion_mean_error_err=single_mean_err_err,
            bright_raw_error=br_raw_err,
            bright_raw_error_err=br_raw_err_err,
            dark_raw_error=dk_raw_err,
            dark_raw_error_err=dk_raw_err_err,
            bright_unconditional_fidelity=br_uncond_fid,
            bright_unconditional_fidelity_err=br_uncond_fid_err,
            dark_unconditional_fidelity=dk_uncond_fid,
            dark_unconditional_fidelity_err=dk_uncond_fid_err,
            mean_unconditional_fidelity=mean_uncond_fid,
            mean_unconditional_fidelity_err=mean_uncond_fid_err,
        )
        by_pair[mj_str] = pair_metric

        tot_erasure_trials_all += e_trials_pair
        tot_erasure_detected_all += e_detected_pair
        tot_qubit_trials_all += br_trials_pair + dk_trials_pair
        tot_qubit_false_erasures_all += br_false_erase_pair + dk_false_erase_pair
        tot_cond_trials_all += br_acc_pair + dk_acc_pair
        tot_cond_correct_all += br_correct_pair + dk_correct_pair
        tot_uncond_correct_all += br_correct_pair + dk_correct_pair

    # Overall totals
    tot_e_missed = tot_erasure_trials_all - tot_erasure_detected_all
    tot_e_det_rate, tot_e_det_rate_err, _ = clopper_pearson_interval(
        tot_erasure_detected_all, tot_erasure_trials_all
    )
    tot_e_missed_rate = (
        tot_e_missed / tot_erasure_trials_all if tot_erasure_trials_all > 0 else 0.0
    )
    tot_e_missed_upper_95 = clopper_pearson_upper_bound(
        tot_e_missed, tot_erasure_trials_all, 0.95
    )

    tot_fe_rate, tot_fe_rate_err, _ = clopper_pearson_interval(
        tot_qubit_false_erasures_all, tot_qubit_trials_all
    )
    tot_cond_fid, tot_cond_fid_err, _ = clopper_pearson_interval(
        tot_cond_correct_all, tot_cond_trials_all
    )
    tot_cond_err = 1.0 - tot_cond_fid
    tot_cond_err_err = tot_cond_fid_err

    tot_uncond_fid, tot_uncond_fid_err, _ = clopper_pearson_interval(
        tot_uncond_correct_all, tot_qubit_trials_all
    )

    return ErasureSPAMResult(
        rid=rid,
        num_ions=num_ions,
        trials_per_point=trials_per_point,
        total_raw_points=num_points,
        total_erasure_trials=tot_erasure_trials_all,
        total_erasure_detected=tot_erasure_detected_all,
        total_erasure_missed=tot_e_missed,
        overall_erasure_detection_rate=tot_e_det_rate,
        overall_erasure_detection_rate_err=tot_e_det_rate_err,
        overall_erasure_missed_rate=tot_e_missed_rate,
        overall_erasure_missed_rate_upper_95=tot_e_missed_upper_95,
        total_qubit_trials=tot_qubit_trials_all,
        total_qubit_false_erasures=tot_qubit_false_erasures_all,
        overall_false_erasure_rate=tot_fe_rate,
        overall_false_erasure_rate_err=tot_fe_rate_err,
        overall_conditional_fidelity=tot_cond_fid,
        overall_conditional_fidelity_err=tot_cond_fid_err,
        overall_conditional_error=tot_cond_err,
        overall_conditional_error_err=tot_cond_err_err,
        overall_unconditional_fidelity=tot_uncond_fid,
        overall_unconditional_fidelity_err=tot_uncond_fid_err,
        by_pair=by_pair,
        points=point_records,
    )
