"""Per-block counts of the symmetric stabilizer benchmarking (SSB) data set, reduced from the run files.

Runs: 69 ``GateHistoricalFixedSSB`` blocks, RIDs 147781-155626 (20-26 Nov 2026): 16 fixed Clifford slots with 32
deferred erasure checks, 30 scan points of 384 trials each, the scan variable ``inserted_gates`` m = 0, 8 or 16 (two
boundary gates are always present). The block RIDs are listed in ``data/inputs/ssb_selection.json``; which
scan points of each block count follows from the run-file data by the rules below.

Datasets read per block RID and scan point i:
  ``ndscan.rid_<RID>.points.axis_0``[i]: inserted-gate count m of the point;
  ``ndscan.rid_<RID>.points.channel_Trial_outcomes``[i]: per-trial outcome code;
  ``ssb.fixed_program.<i>`` (JSON) ``readout_codes``: per-trial readout code; code % 2 is the readout target
      (0: both ions bright for an error-free sequence, 1: both dark);
  ``ssb.deferred_detect`` (JSON): the detection mode the kernel ran (every block: deferred detection);
  ``ssb.ion_loss_stop.<i>`` (JSON, present only if the kernel's ion-loss counter stopped the block).

Accept rule (deferred detection: no mid-sequence detection, the erasure checks are read out once at the end):
outcome 0 = accepted and correct, 1 = accepted and wrong, 2 = erased by a mid-sequence check (does not occur with
deferred detection), 3 = erased by the final erasure detection, -2 = trial not run (ion-loss stop). A trial is
attempted if its outcome is not -2 and accepted if its outcome is 0 or 1.

Two rules decide which points count:
  * ion loss check: a block that the kernel's ion-loss counter stopped (``ssb.ion_loss_stop.*`` present) is not used
    (the control system stopped the block to check the ion crystal; two ions were present afterwards in each case).
    The four such blocks of the series (RIDs 150418, 151317, 155282, 155445) are included in data/raw and listed
    under ``ion_loss_check_blocks`` in the selection file, apart from the used ``blocks``; ``check_ion_loss_blocks``
    verifies from the run files, whenever the pool is built, that each of them holds an ion-loss stop record and
    that no used block does. They enter no count or operating-point value;
  * ended early to recalibrate: the data-taking control stopped a block after a point at which the acceptance had
    dropped (``stop_point``: rejection per gate, ``rejection_trigger``, or an acceptance drop or wrong-outcome
    excess, ``acceptance_drop_trigger``). Points up to and including that point count; the point that was in
    progress when the stop was requested (the next and last recorded one) does not. A trigger at the last recorded
    point drops nothing.

Also from the same block files: the operating settings of each block (``block_settings``: archived calibrations
``archive/...`` and the kernel's records ``ssb.jz2_lut``, ``ssb.idle_gate_mu``, ``ssb.readout_snapshot``,
``ssb.deferred_detect``, ``ssb.fixed_source_sha256``), and from the 701 ``FF60RamseyCheck`` runs of 20-26 Nov 2026
(RIDs 147204-155524) the line-synchronous field modulation measured during the data set (``field_sweeps``).
``operating_calibrations`` returns both.
"""

from __future__ import annotations

import datetime
import json
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
from scipy.optimize import curve_fit

from config import DATA_DIR, RAW_DATA_DIR
from src.data.disk_cache import disk_cached
from src.data.loader import fetch_experiment

SELECTION_FILE = "data/inputs/ssb_selection.json"
TARGETS = ("bright", "dark")
INSERTED_GATES = (0, 8, 16)
NOT_RUN, CORRECT, WRONG, MID_ERASED, FINAL_ERASED = -2, 0, 1, 2, 3

# Acceptance checks of the data-taking control (``stop_point``)
REJECTION_PER_GATE_LIMIT = 0.095  # rejection per inserted gate, 1 - (A_m / A_0)^(1/m), above which a point is low
REJECTION_RUN = 3  # consecutive low m > 0 points that end the block
REJECTION_MIN_ACCEPTED_0 = 300  # accepted m = 0 trials needed before the rejection per gate is evaluated
DROP_DIVISOR = 3  # an accepted count below the running same-m median divided by this is an acceptance drop
DROP_MIN_REFERENCE = 2  # earlier points with the same m needed for the running median
DROP_RUN = 2  # consecutive acceptance drops that end the block
WRONG_LIMIT = 0.10  # wrong fraction of the accepted trials above which a point ends the block
WRONG_MIN_ACCEPTED = 20  # accepted trials needed for the wrong-fraction check


def load_selection() -> Dict:
    with open(DATA_DIR.parent / SELECTION_FILE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def block_rids() -> List[int]:
    """RIDs of the SSB blocks, in run order."""
    return [int(rid) for rid in load_selection()["blocks"]]


def ion_loss_check_rids() -> List[int]:
    """RIDs of the blocks of the series that the ion loss check stopped (not used), in run order."""
    return [int(rid) for rid in load_selection()["ion_loss_check_blocks"]]


def _ion_loss_stop_points(rid: int) -> List[int]:
    """Scan points of the ``ssb.ion_loss_stop.*`` records of a block file (empty if the block was not stopped)."""
    with h5py.File(fetch_experiment(rid), "r") as h5:
        d = h5["datasets"]
        return sorted(int(_json(d, k)["point"]) for k in d if k.startswith("ssb.ion_loss_stop."))


def check_ion_loss_blocks() -> None:
    """Raise if a listed ion-loss-check block has no ion-loss stop record, if a used block has one, or if a block is
    in both lists."""
    used, stopped = block_rids(), ion_loss_check_rids()
    if set(used) & set(stopped):
        raise ValueError(f"blocks listed as used and as stopped by the ion loss check: {sorted(set(used) & set(stopped))}")
    missing = [rid for rid in stopped if not _ion_loss_stop_points(rid)]
    if missing:
        raise ValueError(f"ion-loss-check blocks without an ion-loss stop record: {missing}")
    flagged = [rid for rid in used if _ion_loss_stop_points(rid)]
    if flagged:
        raise ValueError(f"used blocks with an ion-loss stop record: {flagged}")


def _json(datasets, key: str):
    raw = datasets[key][()]
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)


def _counts(outcomes: np.ndarray) -> Dict[str, int]:
    return dict(attempted=int((outcomes != NOT_RUN).sum()), accepted=int(np.isin(outcomes, (CORRECT, WRONG)).sum()),
                wrong=int((outcomes == WRONG).sum()), mid_erased=int((outcomes == MID_ERASED).sum()),
                final_erased=int((outcomes == FINAL_ERASED).sum()))


def block_points(rid: int) -> Tuple[Dict, List[Dict]]:
    """Header (start time, points recorded, ion-loss stop records) and one record per recorded scan point of a
    block: point index, inserted gates m, counts over all trials and per readout target."""
    with h5py.File(fetch_experiment(rid), "r") as h5:
        d = h5["datasets"]
        pre = f"ndscan.rid_{rid}.points."
        mode = _json(d, "ssb.deferred_detect")
        if not mode.get("deferred_detect"):
            raise ValueError(f"RID {rid}: not a deferred-detection block")
        n = np.asarray(d[pre + "axis_0"][()]).astype(int)
        outcomes = np.asarray(d[pre + "channel_Trial_outcomes"][()])
        recorded = min(len(n), len(outcomes))
        stops = sorted((_json(d, k) for k in d if k.startswith("ssb.ion_loss_stop.")), key=lambda r: r["point"])
        points = []
        for i in range(recorded):
            o = np.asarray(outcomes[i]).ravel()
            if not np.all(np.isin(o, (NOT_RUN, CORRECT, WRONG, MID_ERASED, FINAL_ERASED))):
                raise ValueError(f"RID {rid} point {i}: unknown outcome code")
            target = np.asarray(_json(d, f"ssb.fixed_program.{i}")["readout_codes"], int)[: len(o)] % 2
            points.append(dict(point=i, n=int(n[i]), **_counts(o),
                               targets={t: _counts(o[target == k]) for k, t in enumerate(TARGETS)}))
        header = dict(rid=rid, start_time=float(h5["start_time"][()]), points_recorded=recorded,
                      ion_loss_stops=[int(s["point"]) for s in stops])
    return header, points


def rejection_trigger(points: Sequence[Dict]) -> int | None:
    """First point at which the rejection-per-gate check ends the block, or None.

    Points are taken in scan order. The m = 0 points accumulate the running accepted fraction A_0 (accepted over
    attempted trials). Once at least ``REJECTION_MIN_ACCEPTED_0`` m = 0 trials have been accepted, each m > 0 point
    with trials has the rejection per gate r = 1 - (A_m / A_0)^(1/m) (r = 1 if nothing was accepted); the check fires
    at the ``REJECTION_RUN``-th consecutive such point with r > ``REJECTION_PER_GATE_LIMIT``. m = 0 points and points
    not yet evaluated neither count towards nor break the run."""
    accepted_0 = attempted_0 = run = 0
    for p in points:
        m, accepted, attempted = p["n"], p["accepted"], p["attempted"]
        if m == 0:
            accepted_0 += accepted
            attempted_0 += attempted
            continue
        if attempted_0 == 0 or accepted_0 < REJECTION_MIN_ACCEPTED_0 or attempted == 0:
            continue
        r = 1 - ((accepted / attempted) / (accepted_0 / attempted_0)) ** (1 / m) if accepted else 1.0
        run = run + 1 if r > REJECTION_PER_GATE_LIMIT else 0
        if run >= REJECTION_RUN:
            return p["point"]
    return None


def acceptance_drop_trigger(points: Sequence[Dict]) -> int | None:
    """First point at which the acceptance-drop or wrong-outcome check ends the block, or None.

    A point is an acceptance drop if its accepted count is below the median accepted count of the earlier points
    with the same m (at least ``DROP_MIN_REFERENCE`` of them; every point has the same number of trials) divided by
    ``DROP_DIVISOR``. The check fires at the ``DROP_RUN``-th consecutive drop (points of any m), or at a point with more than
    ``WRONG_LIMIT`` wrong outcomes among at least ``WRONG_MIN_ACCEPTED`` accepted trials."""
    earlier: Dict[int, List[int]] = {}
    run = 0
    for p in points:
        accepted, reference = p["accepted"], earlier.setdefault(p["n"], [])
        drop = len(reference) >= DROP_MIN_REFERENCE and accepted < float(np.median(reference)) / DROP_DIVISOR
        run = run + 1 if drop else 0
        reference.append(accepted)
        if run >= DROP_RUN or (accepted >= WRONG_MIN_ACCEPTED and p["wrong"] / accepted > WRONG_LIMIT):
            return p["point"]
    return None


def stop_point(points: Sequence[Dict]) -> int | None:
    """First point at which either acceptance check of the data-taking control fires (the block was then ended
    early to recalibrate), or None."""
    fired = [i for i in (rejection_trigger(points), acceptance_drop_trigger(points)) if i is not None]
    return min(fired) if fired else None


def counted_points(header: Dict, points: Sequence[Dict]) -> List[int]:
    """Indices of the counted points of a block (rules in the module docstring): none if the ion loss check
    stopped the block; otherwise the points up to and including ``stop_point`` (all points if no check fired). The
    point after ``stop_point`` was in progress when the stop was requested and must be the last one recorded."""
    if header["ion_loss_stops"]:
        return []
    stop = stop_point(points)
    if stop is not None and stop < len(points) - 2:
        raise ValueError(f"RID {header['rid']}: {len(points) - stop - 1} points recorded after the stop at point {stop}")
    return list(range(len(points) if stop is None else stop + 1))


def block_counts(rid: int, every_point: bool = False) -> Dict:
    """Counts of one block summed over its counted points (``every_point``: over every recorded point instead), per
    inserted-gate count (keys ``n0``, ``n8``, ``n16``), each with attempted, accepted, wrong, mid_erased,
    final_erased and the per-target attempted / accepted / wrong."""
    header, points = block_points(rid)
    kept = list(range(len(points))) if every_point else counted_points(header, points)
    if not kept:
        raise ValueError(f"RID {rid}: no counted point")
    out = dict(rid=rid, start_time=header["start_time"], points_recorded=header["points_recorded"],
               points_kept=kept)
    for m in INSERTED_GATES:
        cell = [points[i] for i in kept if points[i]["n"] == m]
        out[f"n{m}"] = dict({k: sum(p[k] for p in cell) for k in
                             ("attempted", "accepted", "wrong", "mid_erased", "final_erased")},
                            targets={t: {k: sum(p["targets"][t][k] for p in cell)
                                         for k in ("attempted", "accepted", "wrong")} for t in TARGETS})
    return out


@disk_cached(SELECTION_FILE)
def pool_blocks() -> List[Dict]:
    """Per-block counts over the counted points of every used block in the selection file, in run order, after
    ``check_ion_loss_blocks``."""
    check_ion_loss_blocks()
    return [block_counts(rid) for rid in block_rids()]


# ---------------------------------------------------------------------------------------------------------------
# Operating settings of each block (archived calibration values and the kernel's records in the block file)


def _overrides(h5) -> Dict:
    params = json.loads(h5["expid"][()])["arguments"]["ndscan_params"]
    params = json.loads(params) if isinstance(params, (str, bytes)) else params
    return {k.rsplit(".", 1)[-1]: v[0]["value"] for k, v in params.get("overrides", {}).items()}


def _settings(rid: int) -> Dict:
    with h5py.File(fetch_experiment(rid), "r") as h5:
        ov, ar, ds = _overrides(h5), h5["archive"], h5["datasets"]

        def get(key):
            return float(ar[key][()])

        loop, ramp = ov["pulse_time"], ov["ramp_frac"]
        pis = [get(f"lines.raman{i}.pi_time") for i in (0, 1)]
        # Jz^2 compensation: requested full-turn angle minus the rotation the two beams already apply in the loop.
        corr = np.mod(2 * np.pi * ov["jz2_corr_angle"] - 2 * np.pi * (loop * (1 - ramp) / pis[0] + loop / pis[1]),
                      2 * np.pi)
        lut = _json(ds, "ssb.jz2_lut")
        comp_time = float(np.interp(corr, lut["theta_single"], lut["time"]))
        # Each physical Jz^2 coefficient is half the experiment's rotation angle.
        area = np.pi / (2 * np.array(pis)) * [2 * loop * (1 - ramp), 2 * loop + 8e-6]
        area[0] += corr / 2
        rf = get("lines.Zeeman_D52.pi_time")
        duration = 2 * float(ds["ssb.idle_gate_mu"][()]) * 1e-9 + rf + 5e-6 + 45e-6 + comp_time + 5e-6
        return dict(rid=rid, start=float(h5["start_time"][()]), loop_s=loop, ramp=ramp,
                    mode_frequency_hz=get("volt.frequency_measured"), jz2_lut_theta=lut["theta_single"],
                    jz2_lut_time_s=lut["time"], beam_pi_s=pis, areas_rad=area.tolist(), compensation_rad=corr / 2,
                    compensation_s=comp_time, gate_duration_s=duration, rf_pi_s=rf,
                    readout=_json(ds, "ssb.readout_snapshot"), deferred=_json(ds, "ssb.deferred_detect"),
                    ff_table=dict(amplitude_hz=get("rf.ff60.amp_hz"), phase_rad=get("rf.ff60.phase_rad")),
                    source_hashes=_json(ds, "ssb.fixed_source_sha256"), check_pulses=int(ov.get("check_pulses", 2)),
                    deshelve_pi_s={line: get(f"lines.{line}.pi_time") for line in ("m12_m32", "OP", "m12_p12", "HighOP")},
                    ff180_table=dict(amplitude_hz=float(ar["rf.ff180.amp_hz"][()]) if "rf.ff180.amp_hz" in ar else None,
                                     phase_rad=float(ar["rf.ff180.phase_rad"][()]) if "rf.ff180.phase_rad" in ar else None))


def block_settings(rid: int) -> Dict:
    """Operating point of one counted block: gate loop time ``loop_s`` and ramp fraction (expid overrides), measured
    mode frequency, the kernel's Jz^2 compensation look-up table, the two Raman beam pi times, the beam areas (rad;
    the Jz^2 compensation added to beam 0), the compensation angle and time, the gate duration (two idle gates, RF
    pi pulse, fixed gaps, compensation), the RF pi time, the kernel's readout and deferred-detection records, the
    four deshelving pi times, the 60 and 180 Hz feed-forward tables in force, the program source hashes, and the
    exposure (inserted gates times attempted trials, summed over the counted points)."""
    block = next(b for b in pool_blocks() if b["rid"] == rid)
    return dict(_settings(rid), exposure=sum(m * block[f"n{m}"]["attempted"] for m in INSERTED_GATES))


# ---------------------------------------------------------------------------------------------------------------
# 60 Hz field checks: FF60RamseyCheck runs of 20-26 Nov 2026 (RIDs 147204-155524)

FIELD_CHECK_DAYS = ("2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26")
SWEEP_GAP_S = 300.0
RAMSEY_WAIT_S = 0.002


def _p_return(d, pi):
    """Return probability of the finite-pulse spin-5/2 Ramsey sequence (two pi/2 pulses of length pi/2, 2 ms wait)
    at detuning d (Hz) for RF pi time ``pi``."""
    z = 2 * d * pi
    s = np.sqrt(1 + z * z)
    c, v = np.cos(np.pi / 4 * s), np.sin(np.pi / 4 * s) / s
    return np.abs((c + 1j * z * v) ** 2 * np.exp(1j * np.pi * d * RAMSEY_WAIT_S)
                  + v * v * np.exp(-1j * np.pi * d * RAMSEY_WAIT_S)) ** 10


def ramsey_model(x, mu, split, a, b, pi):
    """Mean return probability of the two ions (Zeeman splittings mu +- split/2 from the probe detuning x)."""
    return b + a * (_p_return(mu - x + split / 2, pi) + _p_return(mu - x - split / 2, pi)) / 2


def _field_check_runs() -> List[Dict]:
    """Delay, probe detunings, mean return probability and error, trigger-to-probe time and feed-forward state of
    every FF60RamseyCheck run in data/raw started on ``FIELD_CHECK_DAYS`` (UTC)."""
    rows = []
    for path in sorted(RAW_DATA_DIR.glob("*-FF60RamseyCheck.h5")):
        rid = int(path.name.split("-")[0])
        with h5py.File(path, "r") as h5:
            ds, ar = h5["datasets"], h5["archive"]
            start = float(h5["start_time"][()])
            if datetime.datetime.fromtimestamp(start, datetime.timezone.utc).strftime("%Y-%m-%d") not in FIELD_CHECK_DAYS:
                continue
            pre = f"ndscan.rid_{rid}.points."
            if pre + "axis_0" not in ds:
                continue
            ov = _overrides(h5)

            def get(key):
                return float(ar[key][()]) if key in ar else None

            rows.append(dict(rid=rid, start=start, mode=ov.get("ff60_mode", int(ar["rf.ff60.enable"][()])),
                             delay=ov["line_trigger_delay"], x=np.asarray(ds[pre + "axis_0"][()], float),
                             y=np.asarray(ds[pre + "channel_P_avg"][()], float),
                             e=np.maximum(np.asarray(ds[pre + "channel_P_avg_err"][()], float), 1e-3),
                             t=float(ds["rf.line_trigger_elapsed_mu"][()]) * 1e-9 + .001,
                             pi=float(ar["lines.Zeeman_D52.pi_time"][()]),
                             ff_table=dict(amplitude_hz=get("rf.ff60.amp_hz"), phase_rad=get("rf.ff60.phase_rad")),
                             ff180_table=dict(amplitude_hz=get("rf.ff180.amp_hz"), phase_rad=get("rf.ff180.phase_rad"))))
    return rows


@disk_cached()
def field_sweeps() -> List[Dict]:
    """Fitted line-synchronous field modulation of every field-check sweep.

    A sweep is a run of FF60RamseyCheck acquisitions taken back to back (start-time gap below 300 s) with the same
    feed-forward mode and tables, each at one delay after the mains zero crossing (``line_trigger_delay``); sweeps of
    fewer than six runs are not used. Per sweep the finite-pulse Ramsey model (``ramsey_model``) is fitted to all
    runs together (starts at a splitting of 0, 40 and 80 Hz; lowest chi2 kept), then each run's centre frequency
    with the shape held fixed. The centres against the time since the trigger are fitted with a constant plus a
    60 Hz sinusoid (six-delay checks) or 60, 120 and 180 Hz sinusoids (sweeps with at least 18 delays, a full
    mains cycle). Returned per sweep: RIDs, UTC start, feed-forward mode and tables, per-harmonic amplitude, error
    and phase, the 60 Hz values at top level, chi2 and degrees of freedom of the sinusoid fit and the per-run
    centres. Amplitudes are the fitted modulation of the centre frequency (no Ramsey-window correction)."""
    rows = sorted(_field_check_runs(), key=lambda r: r["start"])

    def key(r):
        return r["mode"], json.dumps(r["ff_table"]), json.dumps(r["ff180_table"])

    groups: List[List[Dict]] = []
    for r in rows:
        if not groups or key(r) != key(groups[-1][-1]) or r["start"] - groups[-1][-1]["start"] > SWEEP_GAP_S:
            groups.append([])
        groups[-1].append(r)
    out = []
    for g in groups:
        if len(g) < 6:
            continue
        X, Y, E = (np.concatenate([r[k] for r in g]) for k in ("x", "y", "e"))
        pi = g[0]["pi"]

        def fun(x, mu, s, a, b):
            return ramsey_model(x, mu, s, a, b, pi)

        fits = []
        for s in (0, 40, 80):
            try:
                v, _ = curve_fit(fun, X, Y, p0=[0, s, 1, 0], sigma=E, bounds=([-120, 0, 0, -.5], [120, 250, 1.5, .5]),
                                 maxfev=4000)
                fits.append((np.sum(((Y - fun(X, *v)) / E) ** 2), v))
            except RuntimeError:
                pass
        if not fits:
            continue
        v = min(fits, key=lambda f: f[0])[1]
        centres = []
        for r in g:
            try:
                po, cov = curve_fit(lambda x, mu: fun(x, mu, *v[1:]), r["x"], r["y"], p0=[0], sigma=r["e"],
                                    absolute_sigma=True, bounds=([-120], [120]))
            except RuntimeError:
                continue
            centres.append(dict(rid=r["rid"], time_s=r["t"], centre_hz=float(po[0]),
                                centre_err_hz=float(np.sqrt(cov[0, 0]))))
        t, y, e = (np.array([c[k] for c in centres]) for k in ("time_s", "centre_hz", "centre_err_hz"))
        harmonics = (60, 120, 180) if len({round(r["delay"], 6) for r in g}) >= 18 else (60,)
        D = np.c_[np.ones(len(t)), *[f(2 * np.pi * h * t) for h in harmonics for f in (np.sin, np.cos)]]
        if len(t) <= D.shape[1]:
            continue
        cov = np.linalg.inv((D.T / e ** 2) @ D)
        beta = cov @ (D.T @ (y / e ** 2))
        comp = {}
        for i, h in enumerate(harmonics):
            s_, c_ = beta[1 + 2 * i], beta[2 + 2 * i]
            comp[str(h)] = dict(amplitude_hz=float(np.hypot(s_, c_)),
                                amplitude_err_hz=float(np.sqrt(max(cov[1 + 2 * i, 1 + 2 * i], cov[2 + 2 * i, 2 + 2 * i]))),
                                phase_rad=float(np.arctan2(c_, s_)))
        out.append(dict(rids=[r["rid"] for r in g],
                        utc=datetime.datetime.fromtimestamp(g[0]["start"], datetime.timezone.utc).isoformat(), mode=g[0]["mode"],
                        ff_table=g[0]["ff_table"], ff180_table=g[0]["ff180_table"], harmonics=comp,
                        amplitude_hz=comp["60"]["amplitude_hz"], amplitude_err_hz=comp["60"]["amplitude_err_hz"],
                        phase_rad=comp["60"]["phase_rad"], chi2=float(np.sum(((y - D @ beta) / e) ** 2)),
                        dof=len(t) - D.shape[1], points=centres))
    return out


@disk_cached(SELECTION_FILE)
def operating_calibrations() -> Dict:
    """``operating``: ``block_settings`` of every counted block (run order); ``field_sweeps``: ``field_sweeps()``."""
    return dict(operating=[block_settings(b["rid"]) for b in pool_blocks()], field_sweeps=field_sweeps())
