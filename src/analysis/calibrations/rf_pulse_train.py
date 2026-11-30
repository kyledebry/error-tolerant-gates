"""Signed RF over-rotation of the D5/2 Zeeman pi pulse from pulse-train calibrations taken during the SSB data set.

Runs: ten pairs of RFSpectroscopy pulse-train runs, 21-25 Nov 2026 (``PAIRS``). Each run plays trains of N RF pi pulses
(``xy_train`` N = 2, 10, 20, 30, 40, 60, all at the same phase, 2 ions, optical pumping and shelving to m = -5/2,
13 Hz pulse detuning) with the stored pi time scaled by s = 0.998 (first run of the pair) or 1.002 (second run); the
scaled pi time is the archived ``lines.Zeeman_D52.pi_time`` of each run.

Per run: an over-rotation e' leaves N pi e' after N pulses, and the return probability of the spin 5/2 from -5/2 is
cos^10 of half that angle, so P(N) = A cos^10(pi N e' / 2) + (1 - A) / 6 is fitted to the survival
(``points.channel_P_avg``, errors ``points.channel_P_avg_err`` floored at 1e-3) for |e'| (``fit_abs_over_rotation``;
starts at |e'| = 2e-4 ... 5e-3, lowest chi2 kept). With the run at scale s the over-rotation is e + (s - 1), so the
two runs of a pair give |e - d| and |e + d| (d = half the difference of the two scales, 0.002) and the signed
over-rotation of the stored pi pulse is e = (|e + d|^2 - |e - d|^2) / (4 d) (``train_reading``).
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy.optimize import curve_fit

from src.data.disk_cache import disk_cached
from src.data.loader import fetch_experiment

# (run at pi-time scale 0.998, run at scale 1.002), in time order of the readings as used for the SSB budget
PAIRS: Tuple[Tuple[int, int], ...] = (
    (150425, 150426), (150546, 150547), (155364, 155365), (152651, 152652), (152180, 152181),
    (151281, 151282), (151716, 151717), (150862, 150863), (154404, 154405), (154167, 154168))
K_PI = np.pi / 2
ERROR_FLOOR = 1e-3
STARTS = (2e-4, 5e-4, 1e-3, 2e-3, 5e-3)


def train_run(rid: int) -> Dict:
    """Train lengths N, survival P(N) and its error (sorted by N), and the archived (scaled) RF pi time of one run."""
    with h5py.File(fetch_experiment(rid), "r") as h5:
        params = json.loads(h5["expid"][()])["arguments"]["ndscan_params"]
        params = json.loads(params) if isinstance(params, (str, bytes)) else params
        axes = params["scan"]["axes"]
        if len(axes) != 1 or not axes[0]["fqn"].endswith(".xy_train"):
            raise ValueError(f"RID {rid}: not a pulse-train scan")
        xy_phase = params["overrides"].get("rf_spectroscopy.RFSpectroscopy.xy_phase", [{"value": 0.0}])[0]["value"]
        if float(xy_phase) != 0.0:
            raise ValueError(f"RID {rid}: not a same-phase train")
        pre = f"ndscan.rid_{rid}.points."
        d = h5["datasets"]
        n = np.asarray(d[pre + "axis_0"][()], float)
        y = np.asarray(d[pre + "channel_P_avg"][()], float)
        e = np.asarray(d[pre + "channel_P_avg_err"][()], float)
        pi = float(h5["archive"]["lines.Zeeman_D52.pi_time"][()])
    order = np.argsort(n)
    return dict(rid=rid, n=n[order], p=y[order], p_err=e[order], pi_time_s=pi)


def _model(N, A, eps):
    return A * np.cos(K_PI * N * eps) ** 10 + (1 - A) / 6


def fit_abs_over_rotation(n, y, e) -> Dict:
    """Fit of P(N) = A cos^10(pi N |e| / 2) + (1 - A) / 6: |e|, its error, A and chi2."""
    sigma = np.maximum(e, ERROR_FLOOR)
    best = None
    for e0 in STARTS:
        try:
            po, pc = curve_fit(_model, n, y, p0=[0.95, e0], sigma=sigma, absolute_sigma=True,
                               bounds=([0.5, 0.0], [1.05, 0.05]), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        chi = float(np.sum(((y - _model(n, *po)) / sigma) ** 2))
        if best is None or chi < best[2]:
            best = (po, pc, chi)
    if best is None:
        raise RuntimeError("pulse-train fit failed")
    po, pc, chi = best
    return dict(abs_e=float(po[1]), abs_e_err=float(np.sqrt(pc[1, 1])), amplitude=float(po[0]), chi2=chi,
                dof=len(n) - 2)


def train_reading(pair: Tuple[int, int]) -> Dict:
    """Signed over-rotation e (fraction) of the stored RF pi pulse from one pair of runs, with the per-run fits."""
    runs = [train_run(rid) for rid in pair]
    base = np.mean([r["pi_time_s"] for r in runs])
    scales = [r["pi_time_s"] / base for r in runs]
    if not scales[0] < scales[1]:
        raise ValueError(f"RIDs {pair}: first run is not the shorter pulse")
    fits = [fit_abs_over_rotation(r["n"], r["p"], r["p_err"]) for r in runs]
    d = (scales[1] - scales[0]) / 2
    e = (fits[1]["abs_e"] ** 2 - fits[0]["abs_e"] ** 2) / (4 * d)
    return dict(rids=list(pair), e=float(e), half_scale_step=float(d), scales=[float(s) for s in scales],
                pi_time_s=float(base), abs_e=[f["abs_e"] for f in fits], fits=fits)


@disk_cached()
def train_readings() -> List[Dict]:
    """``train_reading`` of every pair in ``PAIRS``, in that order."""
    return [train_reading(p) for p in PAIRS]
