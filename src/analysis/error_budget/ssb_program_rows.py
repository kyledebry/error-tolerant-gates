"""SSB error-budget rows computed by replaying the benchmarking programs through an error channel, at the operating
point of the 69 ``GateHistoricalFixedSSB`` blocks RIDs 147781-155626 (20-26 Nov 2026).

Programs: ``src.simulation.ssb_programs.ssb_programs`` in the layout of the blocks (16 slots, n = 0, 8 and 16 filled
slots, A/D checks with a final A), 8 groups of twelve trials per program seed. Replays: ``src.simulation.ssb_replay``
with the four-pulse deferred checks the blocks ran. Timing (exposure-weighted over the blocks, ``replay_timing``): RF
pi time, gate duration, loop time, the Jz^2 look-up table of each block, and the deshelving stages of each check (two
attempts of 21 us plus the 729 pi time on each of the lines m12_m32 and OP, 10 us per line, 17 us guard). The error
per inserted gate is ``ssb_replay.decay_errors`` over n (raw: correct and accepted; detected: correct among accepted).

Rows (``rows()``; raw and detected with value, low, high):
  d52_returns       Raman scattering returns to D5/2: the Clebsch-Gordan gate channel (``scattering_gate_superop``)
                    at the measured loss per gate (``ssb_raman_rows`` row ``scattering_loss``), one gate on the twelve
                    input states and one ideal check; raw = full raw error minus the loss, detected = wrong among
                    accepted, both as ratios to the loss, so the range follows the loss;
  line_field        60 Hz field: quadratic response of the time-resolved field replay (``ssb_replay.field_replay``,
                    RF phase feed-forward on every pulse) to the feed-forward table amplitude and the residual in and
                    out of phase (``line_response``), applied per block to its table and the last good feed-forward-on
                    field check before it (``line_field_estimate``);
  line_harmonics    120 and 180 Hz: response per Hz^2 of the same replay (``harmonic_response``) times the exposure-
                    weighted squared residual of the mains-cycle field checks before and after each block run with
                    the block's 180 Hz table, window-corrected by the 2 ms Ramsey gain sinc(f T);
  ion_splitting     static ion-ion Zeeman splitting of the RF line (``zeeman_splitting.ion_splitting_hz``, RIDs
                    138772/138773) on every RF pulse, minus the ideal programs;
  rf_over_rotation  residual RF over-rotation e of the pulse-train-calibrated pi time: Gaussian with the rms of the
                    ten pulse-train readings taken during the data set (``rf_pulse_train``), through the replay as a
                    function of |e| (quadratic fit over ``E_GRID``), splitting subtracted; 4000 bootstrap draws;
  rf_offset         common detuning d of the RF from the carrier: a(e) <d^2> + b(e) <d> with a, b from the replay at
                    d = +-2 Hz, with the offset moments of the blocks (``ssb_rf_offsets.offset_moments``);
  missed_flags      leaked population that passes all checks: the replay with imperfect deshelving matched to the
                    blocks (``ssb_deshelving``), per injected leak, plus half the square of the single-ion
                    fluorescence miss (``detection_miss``, RIDs 145985-145994), times the total raw leakage of the
                    budget rows (``missed_flags_row``).
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, Iterable

import numpy as np

from src.analysis.calibrations.raman_scattering import BRANCHING_RATIO_D52
from src.data.disk_cache import disk_cached
from src.simulation import ssb_programs as S
from src.simulation import ssb_replay as R

SELECTION_FILE = "data/inputs/ssb_selection.json"
KIND = "calibrated_model"
GROUP = "undetectable"
NS = (0, 8, 16)
SLOTS, GROUPS = 16, 8
FIELD_SEEDS = (1000, 1001)
RF_SEEDS = tuple(range(1000, 1006))
FIELD_AMP_HZ = 4.0                      # amplitude at which the quadratic field responses are evaluated
HARMONICS = (120, 180)
E_GRID = (0.0, 2e-4, 6e-4, 1.2e-3, 1.8e-3, 2.4e-3, 3e-3)
D_HZ = 2.0                              # common detuning of the offset response
RF_DRAWS, RF_SEED, QUADRATURE_SEED, QUADRATURE_POINTS = 4000, 20261126, 1, 400
FIELD_NOISE_SEED, FIELD_NOISE_DRAWS = 20261118, 2000
BRANCHING = BRANCHING_RATIO_D52        # P3/2 -> D5/2 branching (src.analysis.calibrations.raman_scattering)
DESHELVE_ATTEMPT_S, DESHELVE_LINE_S, DESHELVE_GUARD_S = 21e-6, 10e-6, 17e-6
RF_GAP_S, HALF_GATE_EXTRA_S = 4e-6, 24e-6
CHECK_TAIL_GAPS_S = (4e-6, 5e-6)


# ------------------------------------------------------------------ operating point
def _operating():
    from src.analysis.benchmarking.ssb_blocks import operating_calibrations

    op = operating_calibrations()["operating"]
    w = np.array([o["exposure"] for o in op], float)
    return op, w / w.sum()


def replay_timing(op=None, w=None) -> Dict:
    """Exposure-weighted timing of the blocks for the replays (``ssb_replay.field_replay`` keys)."""
    if op is None:
        op, w = _operating()

    def avg(key):
        return float(w @ np.array([o[key] for o in op]))
    desh = sum(float(w @ np.array([DESHELVE_LINE_S + 2 * (DESHELVE_ATTEMPT_S + o["deshelve_pi_s"][line]) for o in op]))
               for line in ("m12_m32", "OP")) + DESHELVE_GUARD_S
    theta = np.linspace(0, 2 * np.pi, 129)
    lut = w @ np.array([np.interp(theta, o["jz2_lut_theta"], o["jz2_lut_time_s"]) for o in op])
    return dict(pi_time_s=avg("rf_pi_s"), check_gaps_s=[desh, desh, *CHECK_TAIL_GAPS_S], rf_gap_s=RF_GAP_S,
                half_gate_s=avg("loop_s") + HALF_GATE_EXTRA_S, gate_s=avg("gate_duration_s"),
                jz2_theta=theta.tolist(), jz2_time_s=lut.tolist())


def _stage(values, kind=KIND):
    """Value (first entry) with the range spanned by all entries."""
    return dict(value=float(values[0]), low=float(min(values)), high=float(max(values)), kind=kind)


def _sd_stage(centre, draws, kind=KIND):
    sd = float(np.std(draws))
    return dict(value=float(centre), low=max(0.0, float(centre) - sd), high=float(centre) + sd, kind=kind)


# ------------------------------------------------------------------ field replays
def _field_errors(timing, amp_ff, res_in, res_quad, freq=60.0):
    """Replay errors with the 60 Hz table amp_ff and a residual (in phase, quadrature) at ``freq``."""
    if freq == 60.0:
        def field(p):
            return R.Sine([(amp_ff + res_in, 60.0, p), (res_quad, 60.0, p + np.pi / 2)])

        def table(p):
            return R.Sine([(amp_ff, 60.0, p)])
    else:
        def field(p):
            return R.Sine([(res_in, freq, p * freq / 60.0)])

        def table(p):
            return R.Sine([(0.0, 60.0, 0.0)])
    return R.field_errors(field, table, timing, NS, FIELD_SEEDS, GROUPS, SLOTS)


@disk_cached(SELECTION_FILE)
def line_response(timing=None) -> Dict:
    """Quadratic 60 Hz response x H x of the raw and detected error per gate, x = (table amplitude, residual in
    phase, residual in quadrature) in Hz, from five replays at ``FIELD_AMP_HZ`` (eight mains phases, two program
    seeds). Returns dict(coordinate_order, response_matrices {raw, detected}, cases, timing)."""
    timing = replay_timing() if timing is None else timing
    a = FIELD_AMP_HZ
    cases = {name: _field_errors(timing, *x) for name, x in (
        ("zero", (0, 0, 0)), ("ff_only", (a, 0, 0)), ("residual_only", (0, a, 0)), ("parallel", (a, a, 0)),
        ("quadrature", (a, 0, a)))}
    matrices = {}
    for key in ("raw", "detected"):
        def v(name):
            return (cases[name][key] - cases["zero"][key]) / a ** 2
        f, r = v("ff_only"), v("residual_only")
        c, d = (v("parallel") - f - r) / 2, (v("quadrature") - f - r) / 2
        h = np.array([[f, c, d], [c, r, 0], [d, 0, r]])
        ev = np.linalg.eigvalsh(h)
        if ev.min() < -max(1e-12, ev.max() * 1e-2):
            raise ValueError("non-positive quadratic field response")
        matrices[key] = h.tolist()
    return dict(coordinate_order=["ff_table_amplitude", "residual_in_phase", "residual_in_quadrature"],
                response_matrices=matrices, cases=cases, timing=timing)


@disk_cached(SELECTION_FILE)
def harmonic_response(timing=None) -> Dict:
    """Raw and detected error per gate per Hz^2 of a 120 and a 180 Hz field component (60 Hz table off), from the
    replay at ``FIELD_AMP_HZ``; ``quadratic_check``: the same at half the amplitude over the response."""
    timing = replay_timing() if timing is None else timing
    zero = _field_errors(timing, 0.0, 0.0, 0.0, 120.0)
    out = {}
    for f in HARMONICS:
        full = _field_errors(timing, 0.0, FIELD_AMP_HZ, 0.0, float(f))
        half = _field_errors(timing, 0.0, FIELD_AMP_HZ / 2, 0.0, float(f))
        resp = {k: (full[k] - zero[k]) / FIELD_AMP_HZ ** 2 for k in ("raw", "detected")}
        out[str(f)] = dict(resp, quadratic_check={k: (half[k] - zero[k]) / (FIELD_AMP_HZ / 2) ** 2 / resp[k]
                                                   for k in resp})
    return out


def window_gain(freq_hz: float) -> float:
    """Gain sinc(f T) of the field checks' T = 2 ms Ramsey window for a modulation at ``freq_hz``."""
    from src.analysis.benchmarking.ssb_blocks import RAMSEY_WAIT_S

    return float(np.sinc(freq_hz * RAMSEY_WAIT_S))


def line_field_estimate(inputs=None, response=None) -> Dict:
    """60 Hz row from the feed-forward-on field checks and the 60 Hz feed-forward table of each block.

    ``inputs`` = (sweeps, records, operating) of ``ssb_budget.ssb_field_inputs`` (records: the check
    before each block and its exposure weight); ``response``: ``line_response()``. Per block: the applied table, the
    measured residual m in the frame of the applied table, the noise sigma of the check (per quadrature) and the
    fraction g of the measured residual that a table update after the check removed. Value: exposure-weighted
    x H x with x = (table amplitude, Re m, Im m) and |m|^2 replaced by |m|^2 + (4 g - 2) sigma^2 (the check noise
    adds 2 sigma^2 where the table was left alone and is imprinted by an update); uncertainty: one standard
    deviation over 2000 draws of the check noise, common to the blocks sharing a check."""
    if inputs is None:
        from src.analysis.error_budget.ssb_budget import ssb_field_inputs
        inputs = ssb_field_inputs()
    response = line_response() if response is None else response
    sweeps, records, operating = inputs
    weights = np.array([w for _, w in records])
    amplitude = np.array([s["amplitude_hz"] for s, _ in records])
    uncertainty = np.array([s["amplitude_err_hz"] for s, _ in records])
    sinc = window_gain(60.0)
    square = [np.average(v ** 2, weights=weights) / sinc ** 2
              for v in (amplitude, np.maximum(0, amplitude - uncertainty), amplitude + uncertainty)]
    sweep_index = {id(s): i for i, s in enumerate(sweeps)}
    ff, m, sigma, gain, rot, which = [], [], [], [], [], []
    for (s, _), o in zip(records, operating):
        old, current = s["ff_table"], o["ff_table"]
        table_applied = old["amplitude_hz"] * np.exp(1j * old["phase_rad"])
        table_operating = current["amplitude_hz"] * np.exp(1j * current["phase_rad"])
        measured = s["amplitude_hz"] / sinc * np.exp(1j * s["phase_rad"])
        ff.append(current["amplitude_hz"])
        rot.append(np.exp(-1j * current["phase_rad"]))
        m.append((table_applied + measured - table_operating) * rot[-1])
        sigma.append(s["amplitude_err_hz"] / sinc)
        gain.append(float(np.clip(((table_operating - table_applied) / measured).real, 0, 1)) if abs(table_operating - table_applied) > 1e-9 else 0.0)
        which.append(sweep_index[id(s)])
    ff, m, sigma, gain, rot, which = map(np.array, (ff, m, sigma, gain, rot, which))
    rng = np.random.default_rng(FIELD_NOISE_SEED)
    noise = (rng.normal(size=(FIELD_NOISE_DRAWS, len(sweeps)))
             + 1j * rng.normal(size=(FIELD_NOISE_DRAWS, len(sweeps))))[:, which] * sigma
    values = {}
    for name, matrix in response["response_matrices"].items():
        H = np.array(matrix)

        def estimate(res):
            quad = (H[0, 0] * ff ** 2 + 2 * ff * (H[0, 1] * res.real + H[0, 2] * res.imag)
                    + H[1, 1] * (np.abs(res) ** 2 + (4 * gain - 2) * sigma ** 2))
            return np.average(quad, weights=weights, axis=-1)
        centre = float(max(0.0, estimate(m)))
        sd = float(np.std(np.maximum(0.0, estimate(m + (1 - gain) * noise * rot))))
        values[name] = dict(value=centre, low=max(0.0, centre - sd), high=centre + sd, kind="sequence_model",
                            uncorrected=float(np.average(H[0, 0] * ff ** 2 + 2 * ff * (H[0, 1] * m.real + H[0, 2] * m.imag)
                                                         + H[1, 1] * np.abs(m) ** 2, weights=weights)))
    return dict(detected=values["detected"], raw=values["raw"], rms_amplitude_hz=float(np.sqrt(square[0])),
                rids=sorted({rid for s, w in records if w for rid in s["rids"]}), latest_check=sweeps[-1],
                checks_used=len({tuple(s["rids"]) for s, _ in records}),
                residual_after_table_updates_rms_hz=float(np.sqrt(np.average(np.abs(m) ** 2, weights=weights))),
                residual_noise_corrected_rms_hz=float(np.sqrt(max(0.0, np.average(
                    np.abs(m) ** 2 + (4 * gain - 2) * sigma ** 2, weights=weights)))),
                table_update_fraction=float(np.average(gain, weights=weights)))


def harmonics_estimate(operating, weights, sweeps, response, gains=None) -> Dict:
    """120 and 180 Hz row. Per block the mains-cycle field checks (feed-forward on, chi2/dof < 3, 180 Hz amplitude
    error < 1 Hz) run with the block's 180 Hz table (all checks if none), the last one before and the first one
    after the block; squared amplitude a^2 / gain^2 - 2 sigma^2 / gain^2 (floored at 0) averaged over them,
    exposure-weighted over the blocks, times the response per Hz^2. Uncertainty: 2 a sigma of each check propagated
    with its weight."""
    gains = {str(h): window_gain(h) for h in HARMONICS} if gains is None else gains
    runs = [s for s in sweeps if "180" in s["harmonics"] and s["mode"] == 1 and s["dof"] > 0
            and s["chi2"] / s["dof"] < 3.0 and s["harmonics"]["180"]["amplitude_err_hz"] < 1.0]
    t_run = np.array([datetime.fromisoformat(s["utc"]).timestamp() for s in runs])
    est = {h: np.zeros(len(operating)) for h in gains}
    jac = {h: np.zeros((len(operating), len(runs))) for h in gains}
    da2 = {h: np.array([2 * s["harmonics"][h]["amplitude_hz"] / g * s["harmonics"][h]["amplitude_err_hz"] / g
                        for s in runs]) for h, g in gains.items()}
    used = set()
    for i, o in enumerate(operating):
        same = [j for j, s in enumerate(runs) if s["ff180_table"] == o["ff180_table"]] or list(range(len(runs)))
        before = [j for j in same if t_run[j] <= o["start"]]
        after = [j for j in same if t_run[j] > o["start"]]
        pick = ([before[-1]] if before else []) + ([after[0]] if after else [])
        used.update(pick)
        for h, g in gains.items():
            est[h][i] = np.mean([max(0.0, (runs[j]["harmonics"][h]["amplitude_hz"] / g) ** 2
                                     - 2 * (runs[j]["harmonics"][h]["amplitude_err_hz"] / g) ** 2) for j in pick])
            for j in pick:
                jac[h][i, j] += 1 / len(pick)
    out = {}
    for name in ("raw", "detected"):
        value, var = 0.0, 0.0
        for h in gains:
            r = response[h][name]
            value += r * float(weights @ est[h])
            var += float(np.sum(((weights @ jac[h]) * da2[h] * r) ** 2))
        sd = float(np.sqrt(var))
        out[name] = dict(value=value, low=max(0.0, value - sd), high=value + sd, kind=KIND)
    out["rms_hz"] = {h: float(np.sqrt(weights @ est[h])) for h in gains}
    out["gains"] = gains
    out["checks_used"] = sorted(runs[j]["rids"][0] for j in used)
    return out


# ------------------------------------------------------------------ RF replays
def rf_case(d_common, over, split, pi_time):
    """``decay_errors`` with RF detunings d +- split / 2 on the two ions and over-rotation ``over`` on every pulse."""
    ops = R.build_ops(d_common + split / 2, d_common - split / 2, over, pi_time=pi_time, check_pulses=4)
    return R.decay_errors(R.state_cells(ops, NS, RF_SEEDS, GROUPS, SLOTS))


@disk_cached(SELECTION_FILE)
def rf_cases(splits=None, pi_time=None) -> Dict:
    """Replays for the RF rows: ``ideal``; ``splitting`` at the splittings (value, low, high) of
    ``zeeman_splitting.ion_splitting_hz``; ``grid`` {e: {d: errors}} at the splitting value for e in ``E_GRID`` and
    d in (0, +D_HZ, -D_HZ)."""
    if splits is None:
        from src.analysis.calibrations.zeeman_splitting import ion_splitting_hz
        z = ion_splitting_hz()
        splits = (z["value"], z["low"], z["high"])
    pi_time = replay_timing()["pi_time_s"] if pi_time is None else pi_time
    grid = {e: {d: rf_case(d, e, splits[0], pi_time) for d in (0.0, D_HZ, -D_HZ)} for e in E_GRID}
    return dict(ideal=rf_case(0.0, 0.0, 0.0, pi_time), splitting=[rf_case(0.0, 0.0, s, pi_time) for s in splits],
                splits_hz=list(splits), grid=grid, pi_time_s=pi_time)


def ion_splitting_estimate(cases) -> Dict:
    """Splitting minus ideal programs at the splitting value and its two ends."""
    return {k: _stage([max(0.0, c[k] - cases["ideal"][k]) for c in cases["splitting"]]) for k in ("raw", "detected")}


def rf_estimate(grid, split, readings, moments) -> Dict:
    """RF over-rotation and common-offset rows from the replay grid {e: {d: errors}} and the splitting-only errors.

    Residual over-rotation: Gaussian with the rms of the signed pulse-train ``readings`` (fractions). Per e the
    errors error(e, d) = c(e) + a(e) d^2 + b(e) d from d = 0, +-D_HZ; c, a, b quadratic in |e| over the grid and
    averaged over the Gaussian (fixed quadrature). Over-rotation: <c> minus the splitting; offset: <a> <d^2> + <b> <d>
    with the offset ``moments``. Uncertainty: one standard deviation over bootstrap draws of the readings' rms and
    normal draws of the moments (mean, mean square)."""
    es = sorted(grid)
    rng = np.random.default_rng(RF_SEED)
    readings = np.asarray(readings, float)
    rms = float(np.sqrt(np.mean(readings ** 2)))
    rms_draws = np.array([np.sqrt(np.mean(rng.choice(readings, len(readings)) ** 2)) for _ in range(RF_DRAWS)])
    ms = np.maximum(0, rng.normal(moments["mean_square_hz2"], moments["mean_square_err_hz2"], RF_DRAWS))
    mean = rng.normal(moments["mean_hz"], moments["mean_err_hz"], RF_DRAWS)
    z = np.random.default_rng(QUADRATURE_SEED).normal(size=QUADRATURE_POINTS)
    out = dict(rf_over_rotation={}, rf_offset={}, rms=rms)
    for name in ("raw", "detected"):
        c0 = np.array([grid[e][0.0][name] for e in es])
        qa = np.array([(grid[e][D_HZ][name] + grid[e][-D_HZ][name] - 2 * grid[e][0.0][name]) / (2 * D_HZ ** 2)
                       for e in es])
        qb = np.array([(grid[e][D_HZ][name] - grid[e][-D_HZ][name]) / (2 * D_HZ) for e in es])
        pc, pa, pb = (np.polyfit(es, y, 2) for y in (c0, qa, qb))

        def avg(p, s):
            return float(np.mean(np.polyval(p, np.abs(s * z))))

        def over(s):
            return avg(pc, s) - split[name]

        def offs(s, ms_, mean_):
            return avg(pa, s) * ms_ + avg(pb, s) * mean_
        out["rf_over_rotation"][name] = _sd_stage(max(0.0, over(rms)), [over(s) for s in rms_draws])
        out["rf_offset"][name] = _sd_stage(max(0.0, offs(rms, moments["mean_square_hz2"], moments["mean_hz"])),
                                           [offs(s, a, b) for s, a, b in zip(rms_draws, ms, mean)])
    return out


# ------------------------------------------------------------------ scattering returns
def return_ratios(loss, branching=BRANCHING) -> Dict:
    """Raw and detected error of one gate with the scattering channel at ``loss`` per gate (both ions), on the
    twelve input states with one ideal check, as ratios to the loss: raw = (flagged + (1 - flagged) wrong - loss) /
    loss (the return and distortion error beyond the loss), detected = wrong among accepted / loss."""
    ops = R.build_ops()
    states, G = R.twelve_states(ops)
    sup, _ = R.scattering_gate_superop(loss, branching, ops["E"])
    g = R.gate_error_after_check(sup @ R.unitary_superop(G).conj().T, ops, states, G)
    raw = g["flagged"] + (1 - g["flagged"]) * g["wrong_among_accepted"]
    return dict(raw=(raw - loss) / loss, detected=g["wrong_among_accepted"] / loss, flagged=g["flagged"],
                wrong_among_accepted=g["wrong_among_accepted"])


def returns_estimate(loss_stage, ratios) -> Dict:
    return {k: dict(value=loss_stage["value"] * ratios[k], low=loss_stage["low"] * ratios[k],
                    high=loss_stage["high"] * ratios[k], kind=KIND) for k in ("raw", "detected")}


def scattering_loss() -> Dict:
    """Raman loss per gate out of D5/2 (raw stage) at the blocks' beam areas: ``ssb_raman_rows`` row."""
    from src.analysis.error_budget.ssb_raman_rows import rows as raman_rows

    return raman_rows()["scattering_loss"]["raw"]


# ------------------------------------------------------------------ missed flags
def failed_leak(eps, pi_time, seeds=RF_SEEDS, slots=SLOTS) -> float:
    """Wrong and accepted fraction per injected leak: after the filled slot of programs with one inserted gate the
    state is replaced by its normalised leaked branch (m1^2 + m2^2 - 5/2 applied, projected out of the code space);
    the checks' deshelving leaves amplitude sqrt(eps) in m = -3/2, -1/2 (lines m12_m32, OP) and the final stage
    sqrt(eps) in the four non-code levels. Correct: both bright for readout target 0, both not bright for 1."""
    eps = np.asarray(eps, float)
    ops = R.build_ops(pi_time=pi_time, check_pulses=4, deshelve_amplitude=tuple(np.sqrt(eps[:2])))
    c = np.kron(S.code_isometry(), S.code_isometry())
    q = np.eye(36) - c @ c.conj().T
    z = np.arange(-2.5, 3)
    e2 = np.add.outer(z * z, z * z).ravel() - 2.5
    amp = np.array([1, *np.sqrt(eps), 1])
    amp = np.outer(amp, amp).ravel()
    dark = np.array([a != 0 and b != 0 for a in range(6) for b in range(6)])

    def leak(st):
        v = (st * e2) @ q.T
        return v / np.linalg.norm(v, axis=1)[:, None]
    out = []
    for seed in seeds:
        fl, st = R.replay_states(S.ssb_programs(seed, GROUPS, 1, R.SIGN, slots)["rows"], ops, leak)
        pop = np.abs(st * amp) ** 2
        acc = pop.sum(1)
        out.append(np.mean(acc - np.where(fl == 0, pop[:, 0], pop[:, dark].sum(1))))
    return float(np.mean(out))


@disk_cached(SELECTION_FILE)
def wrong_per_injected_leak() -> Dict:
    """``failed_leak`` at the deshelving failures matched to the blocks (central, lower, upper) and the blocks' RF pi
    time."""
    from src.analysis.error_channels.ssb_deshelving import deshelving_failures

    d = deshelving_failures()
    pi = replay_timing()["pi_time_s"]
    return dict(values=[failed_leak(d[k], pi) for k in ("eps", "lower", "upper")], deshelving=d)


def missed_flags_row(components: Iterable[Dict], miss=None, leak=None) -> Dict:
    """Missed-flag row from the full list of budget rows: total raw leakage sum(max(0, raw - detected)) of the rows
    with a raw value, times (wrong per injected leak + p1^2 / 2) for the central, lower and upper deshelving and
    single-ion miss p1 (``detection_miss.single_ion_miss``)."""
    from src.analysis.calibrations.detection_miss import single_ion_miss

    miss = single_ion_miss() if miss is None else miss
    leak = wrong_per_injected_leak()["values"] if leak is None else leak
    p1, dp1 = miss["p1"], miss["p1_err"]
    leakage = sum(max(0.0, r["raw"]["value"] - r["detected"]["value"]) for r in components
                  if r.get("raw") is not None and r["key"] != "missed_flags")
    values = [leakage * (m + 0.5 * p ** 2) for m, p in zip(leak, (p1, max(0.0, p1 - dp1), p1 + dp1))]
    return dict(
        key="missed_flags", label="Missed erasure flags", group=GROUP, raw=None,
        detected=dict(value=values[0], low=min(values), high=max(values), kind=KIND),
        basis=("Two attempts per deshelving stage, failures matched to the blocks; the replay follows the repeated "
               "deshelving maps of every check, one final four-line stage and one final double fluorescence event; a "
               "leaked branch is propagated through the following checks. Single-ion detection miss "
               f"{p1:.2e} +- {dp1:.1e} measured on two bright ions, squared once at final readout; missed bright "
               "events assumed 50 % wrong. The Rabi residual includes preparation and readout, so it is a "
               "conservative transfer estimate. No separate raw value: the leakage is allocated to its generating "
               f"rows (total raw leakage {leakage:.3e})."),
        source=("Deshelving Rabi scans of the four lines matched to the 69 SSB blocks; per-block pi times; detection "
                f"histograms RIDs {', '.join(map(str, miss['rids']))} (18 November)"))


# ------------------------------------------------------------------ rows
def sequence_rows() -> Dict[str, Dict]:
    """The six replay rows (all but ``missed_flags``) keyed by row key (key, label, group, raw, detected, basis,
    source)."""
    from src.analysis.calibrations.rf_pulse_train import train_readings
    from src.analysis.benchmarking.ssb_blocks import operating_calibrations
    from src.analysis.error_budget.ssb_budget import ssb_field_inputs
    from src.analysis.error_channels.ssb_rf_offsets import offset_moments
    from src.analysis.calibrations.zeeman_splitting import ion_splitting_hz

    op, w = _operating()
    timing = replay_timing(op, w)
    out = {}

    loss = scattering_loss()
    ratios = return_ratios(loss["value"])
    ret = returns_estimate(loss, ratios)
    out["d52_returns"] = dict(
        key="d52_returns", label="Scattering returns\nto $D_{5/2}$", group=GROUP, raw=ret["raw"], detected=ret["detected"],
        basis=("Clebsch-Gordan return channel of Raman scattering during the gate (returns during each loop, echo and "
               f"compensation), at the measured loss {loss['value'] * 1e3:.3f}e-3 per gate: one gate on the twelve "
               "input states and one ideal check. Raw: full raw error minus the orthogonal loss "
               f"({ratios['raw']:.4f} of the loss); detected: wrong among accepted ({ratios['detected']:.5f} of the "
               "loss). Range from the loss."),
        source=("Six-sublevel scattering scans of 13 November (RIDs 136521-136571) and 18 November (RIDs "
                "145871-145976); beam areas of the 69 SSB blocks"))

    inputs = ssb_field_inputs()
    field = line_field_estimate(inputs, line_response(timing))
    out["line_field"] = dict(
        key="line_field", label="60 Hz magnetic field", group=GROUP, raw=field["raw"], detected=field["detected"],
        basis=("Field-check residuals before each block and the block's own 60 Hz feed-forward table, including table "
               "updates. Time-resolved replay of the block programs with four-pulse deferred checks (frame error "
               "between pulses and in-pulse detuning, RF phase feed-forward on every pulse), phase-averaged quadratic "
               "response. The noise of each check is removed from the squared residual (it adds 2 sigma^2 where the "
               "table was left alone and is imprinted by a table update); uncertainty: one standard deviation over "
               "2000 draws of the check noise, common to the blocks that share a check."),
        source=(f"Feed-forward-on FF60RamseyCheck field checks during the data set ({field['checks_used']} used), "
                "60 Hz feed-forward table of each of the 69 blocks"))

    data = operating_calibrations()
    harm = harmonics_estimate(op, w, data["field_sweeps"], harmonic_response(timing))
    out["line_harmonics"] = dict(
        key="line_harmonics", label="Line harmonics\n(120, 180 Hz)", group=GROUP, raw=harm["raw"],
        detected=harm["detected"],
        basis=("The blocks fed forward 60 and 180 Hz. Residual 120 and 180 Hz components of the mains-cycle field "
               "checks before and after each block run with its 180 Hz table: rms "
               f"{harm['rms_hz']['120']:.2f} Hz (120 Hz, not fed forward) and {harm['rms_hz']['180']:.2f} Hz (180 Hz) "
               "after the fit-noise correction and the 2 ms Ramsey window gain, exposure-weighted; times the replay "
               "response per Hz^2."),
        source="Mains-cycle FF60RamseyCheck field checks during the data set; 180 Hz table of each block")

    cases = rf_cases(None, timing["pi_time_s"])
    z = ion_splitting_hz()
    split = ion_splitting_estimate(cases)
    out["ion_splitting"] = dict(
        key="ion_splitting", label="Ion–ion Zeeman\nsplitting", group=GROUP, raw=split["raw"], detected=split["detected"],
        basis=(f"Static splitting {z['value']:.2f}({round(z['error'] * 100):d}) Hz of the two ions' RF line on every RF "
               "pulse of the block programs (four-pulse deferred checks, the blocks' RF pi time), minus the ideal "
               "programs; range from the splitting's 68 % interval."),
        source=f"S1/2 Ramsey phase scans RIDs {z['rids'][0]}/{z['rids'][1]} (15 November), scaled to the D5/2 line")

    readings = [r["e"] for r in train_readings()]
    moments = offset_moments()
    rf = rf_estimate(cases["grid"], cases["splitting"][0], readings, moments)
    out["rf_over_rotation"] = dict(
        key="rf_over_rotation", label="RF over-rotation", group=GROUP, **rf["rf_over_rotation"],
        basis=("Finite-RF replay of the block programs as a function of |e| at the residual over-rotation of the "
               f"pulse-train-calibrated RF pi time: Gaussian with the rms {rf['rms'] * 100:.3f} % of the "
               f"{len(readings)} pulse-train readings taken during the data set. Ion splitting subtracted. Uncertainty: "
               f"one standard deviation over {RF_DRAWS} bootstrap draws of that rms."),
        source=("RF pulse-train run pairs (RFSpectroscopy, 21-25 November, RIDs "
                f"{min(min(p['rids']) for p in train_readings())}-{max(max(p['rids']) for p in train_readings())})"))
    out["rf_offset"] = dict(
        key="rf_offset", label="RF common offset", group=GROUP, **rf["rf_offset"],
        basis=(f"a d^2 + b(e) d with a and b from the replay at +-{D_HZ:.0f} Hz, at the residual over-rotation; "
               f"offset of the carrier from the applied RF over {moments['blocks']} blocks: mean "
               f"{moments['mean_hz']:+.2f} +- {moments['mean_err_hz']:.2f} Hz, mean square "
               f"{moments['mean_square_hz2']:.2f} +- {moments['mean_square_err_hz2']:.2f} Hz^2 (Ramsey noise "
               f"{moments['ramsey_noise_hz2']:.1f} Hz^2 removed). Uncertainty: {RF_DRAWS} joint draws."),
        source=("D5/2 Ramsey carrier before and after each block and the block's servo record (RFSpectroscopy and "
                "GateHistoricalFixedSSB runs, 20-26 November)"))

    return out
