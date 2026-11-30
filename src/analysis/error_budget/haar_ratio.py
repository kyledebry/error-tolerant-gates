"""Haar-averaged error of the error-detected entangling gate against the SSB error per gate, under the error budget.

The SSB error is averaged over the twelve symmetric stabilizer input states, the Haar error over all states of the
two-logical-qubit code space. For each error channel of the SSB budget, with the replay model of
``src.simulation.ssb_replay`` (the model the budget's sequence rows use):

* ``haar``: one gate with the channel on Haar-random states of the code space (4 dimensions), followed by one ideal
  erasure check (variants A and D averaged); the wrong fraction among accepted trials. The same for the twelve SSB
  input states (``sss``) and for Haar-random states of their span, the symmetric subspace (``sym``).
* ``ssb_slope``: the slope of the accepted wrong fraction against the number of inserted gates (0, 8, 16 of 16 slots)
  over full SSB programs with the channel switched on, minus the slope of the ideal programs.

Channels: scattering returns to D5/2 (Clebsch-Gordan gate channel at the budget's loss per gate); spin flips from
white transverse field noise at the measured flip rate (field common to both ions, the budget's central case, and
independent per ion); RF ion-ion splitting (2.92 Hz), common RF detuning (2 Hz) and over-rotation (0.04 %). For the RF
channels every RF pulse of the SSB programs carries the error, as in the budget, while the Haar error has it on the
gate's echo pulse only; their responses are quadratic, so the ratio does not depend on the strength to leading order.
The 60 Hz and 120/180 Hz field rows act as a common detuning of the RF pulses and take that channel's ratio; the
missed-flag row is counted at ratio 1.

Combined: 1 - F_Haar = k (1 - F_SSB) with k = sum_rows r_row B_row / sum_rows B_row, B_row the detected budget value
of the row and r_row the Haar / SSB ratio of its channel (``haar_to_ssb_ratio``).
"""
import numpy as np

from src.data.disk_cache import disk_cached
from src.analysis.calibrations.raman_scattering import BRANCHING_RATIO_D52
from src.simulation import ssb_programs as S
from src.simulation import ssb_replay as R

NS = (0, 8, 16)
HAAR_SEED, HAAR_SAMPLES = 20261126, 400
SYM_SEED, SYM_SAMPLES = 20261127, 300
ROW_CHANNELS = {"d52_returns": "scattering_returns", "transverse_field": "spin_flips_common",
                "ion_splitting": "rf_ion_splitting", "rf_offset": "rf_common_detuning",
                "rf_over_rotation": "rf_over_rotation", "line_field": "rf_common_detuning",
                "line_harmonics": "rf_common_detuning", "missed_flags": None}


def budget_inputs():
    """Channel strengths and row weights from the computed SSB budget rows: loss per gate (Raman loss to other
    manifolds, ``ssb_raman_rows``), pooled spin-flip rate gamma (1/s, ``spin_flip_rate.spin_flip_fit``), noise exposure per
    gate (s, the mean inserted-gate duration of the transverse-field row, ``spin_flip_rows.ssb_timing``), and the
    detected value of every budget row (``ssb_budget.component_rows``)."""
    from src.analysis.error_budget.spin_flip_rows import ssb_timing
    from src.analysis.calibrations.spin_flip_rate import spin_flip_fit
    from src.analysis.error_budget.ssb_budget import component_rows

    rows = {r["key"]: r for r in component_rows()}
    detected = {k: r["detected"]["value"] for k, r in rows.items() if r["detected"] is not None}
    return dict(loss_per_gate=rows["scattering_loss"]["raw"]["value"], gamma_flip_s=spin_flip_fit()["gamma"],
                exposure_s=ssb_timing()["gate"], detected=detected)


def _random_states(basis, n, rng):
    z = rng.normal(size=(n, basis.shape[1])) + 1j * rng.normal(size=(n, basis.shape[1]))
    z /= np.linalg.norm(z, axis=1)[:, None]
    return list(z @ basis.T)


@disk_cached()
def channel_errors(loss_per_gate, gamma_flip_s, exposure_s, splitting_hz=2.92, common_detuning_hz=2.0,
                   over_rotation=4e-4):
    """{channel: haar, sym, sss, ssb_slope, haar_over_ssb} and the ideal-program slope ``ssb_slope_ideal``."""
    ideal = R.build_ops()
    sss, G = R.twelve_states(ideal)
    iso = S.code_isometry()
    code, _ = np.linalg.qr(np.kron(iso, iso))
    haar = _random_states(code, HAAR_SAMPLES, np.random.default_rng(HAAR_SEED))
    # the twelve states span three dimensions, up to the leakage of their finite-pulse preparation
    u, sv, _ = np.linalg.svd(np.array(sss).T, full_matrices=False)
    if sv[3] > 0.05 * sv[2]:
        raise ValueError("the twelve input states do not span a three-dimensional subspace")
    sym = _random_states(u[:, :3], SYM_SAMPLES, np.random.default_rng(SYM_SEED))
    GG = R.unitary_superop(G)
    base = R.error_per_gate(ideal, NS)
    channels = {}

    def record(name, sup_err, slope):
        r = {k: R.gate_error_after_check(sup_err, ideal, states, G)["wrong_among_accepted"]
             for k, states in (("haar", haar), ("sym", sym), ("sss", sss))}
        r["ssb_slope"] = slope
        r["haar_over_ssb"] = r["haar"] / slope
        channels[name] = r

    sup, _ = R.scattering_gate_superop(loss_per_gate, BRANCHING_RATIO_D52, ideal["E"])
    record("scattering_returns", sup @ GG.conj().T, R.error_per_gate(ideal, NS, full_gate=sup) - base)
    for name, collective in (("spin_flips_common", True), ("spin_flips_independent", False)):
        sup = R.spin_flip_gate_superop(ideal["E"], gamma_flip_s * exposure_s, collective)
        record(name, sup @ GG.conj().T, R.error_per_gate(ideal, NS, full_gate=sup) - base)
    rf = {"rf_ion_splitting": (splitting_hz / 2, -splitting_hz / 2, 0.0),
          "rf_common_detuning": (common_detuning_hz, common_detuning_hz, 0.0),
          "rf_over_rotation": (0.0, 0.0, over_rotation)}
    for name, (da, db, over) in rf.items():
        noisy = R.build_ops(da, db, over)
        U = noisy["G"] @ G.conj().T
        record(name, R.unitary_superop(U), R.error_per_gate(noisy, NS) - base)
    return dict(channels=channels, ssb_slope_ideal=base)


def haar_to_ssb_ratio(loss_per_gate=None, gamma_flip_s=None, exposure_s=None, detected=None):
    """Factor k in 1 - F_Haar = k (1 - F_SSB) for the budget's mix of detected errors, with its ingredients.

    Arguments default to ``budget_inputs()``. Returns dict(factor, factor_independent_spin_flips (the transverse-field
    row with independent per-ion noise, the lower end of that row), rows {row: budget_detected, channel,
    haar_over_ssb, haar_detected}, rows_not_included_detected_sum, channels, ssb_slope_ideal, inputs)."""
    b = budget_inputs()
    loss_per_gate = b["loss_per_gate"] if loss_per_gate is None else loss_per_gate
    gamma_flip_s = b["gamma_flip_s"] if gamma_flip_s is None else gamma_flip_s
    exposure_s = b["exposure_s"] if exposure_s is None else exposure_s
    detected = b["detected"] if detected is None else detected
    model = channel_errors(loss_per_gate, gamma_flip_s, exposure_s)
    ch = model["channels"]
    rows = {}
    for key, name in ROW_CHANNELS.items():
        r = 1.0 if name is None else ch[name]["haar_over_ssb"]
        rows[key] = dict(budget_detected=detected[key], channel=name, haar_over_ssb=r, haar_detected=r * detected[key])
    total_b = sum(t["budget_detected"] for t in rows.values())
    total_h = sum(t["haar_detected"] for t in rows.values())
    alt = (total_h - rows["transverse_field"]["haar_detected"]
           + ch["spin_flips_independent"]["haar_over_ssb"] * rows["transverse_field"]["budget_detected"])
    return dict(factor=total_h / total_b, factor_independent_spin_flips=alt / total_b, rows=rows,
                rows_not_included_detected_sum=sum(v for k, v in detected.items() if k not in ROW_CHANNELS),
                channels=ch, ssb_slope_ideal=model["ssb_slope_ideal"],
                inputs=dict(loss_per_gate=loss_per_gate, gamma_flip_s=gamma_flip_s, exposure_s=exposure_s))
