"""Ion-ion Zeeman splitting of the D5/2 RF line from two-ion S1/2 Ramsey phase scans.

Runs: RFSpectroscopy RIDs 138772 (Ramsey time T = 2 ms) and 138773 (T = 1/60 s), 15 Nov 2026: two ions, S1/2 RF
Ramsey with the phase of the second pi/2 pulse scanned over 60 random values (``points.axis_0``, turns), 30 trials
per point, with the fraction of trials with 0, 1 and 2 ions bright (``points.channel_P_0/1/2``).

A field difference between the ions makes their Ramsey fringes p_i = b + (C / 2) cos(2 pi x + phi_c +- delta / 2)
differ in phase by delta = 2 pi s T, s the S1/2 splitting between the ions. Per run the joint likelihood of the
0/1/2-bright counts (ions independent) is maximised over (b, C, phi_c, delta) (``relative_phase``; starts on a grid
of phi_c and delta, L-BFGS-B), and the 68 % range of delta is where the profile negative log likelihood is within 0.5
of its minimum (91-point grid on [0, pi]). The T = 1/60 s phase fixes s up to the branches |k + -delta / 2 pi| / T;
the branch nearest the T = 2 ms value is taken. The D5/2 splitting is s times the ratio of the D5/2 and S1/2
Zeeman sublevel spacings in force during the runs (archived ``lines.Zeeman_D52.freq`` / ``lines.Zeeman_S12.freq``;
for comparison the Lande factor ratio g(D5/2) / g(S1/2) = 1.20033 / 2.00232). The one-standard-deviation range is
+- the larger half-width of the 68 % phase range of the T = 1/60 s run, converted the same way.
"""
from __future__ import annotations

import json
from typing import Dict

import h5py
import numpy as np
from scipy.optimize import minimize

from src.data.loader import fetch_experiment

RID_SHORT, RID_LONG = 138772, 138773
G_S12, G_D52 = 2.00232, 1.20033
BRANCHES = 6


def ramsey_scan(rid: int) -> Dict:
    """Phase values (turns), 0/1/2-bright counts, Ramsey time and archived Zeeman spacings of one run."""
    with h5py.File(fetch_experiment(rid), "r") as h5:
        params = json.loads(h5["expid"][()])["arguments"]["ndscan_params"]
        params = json.loads(params) if isinstance(params, (str, bytes)) else params
        ov = {k.rsplit(".", 1)[-1]: v[0]["value"] for k, v in params["overrides"].items()}
        if ov.get("manifold") != "S12" or ov.get("spectroscopy_type") != "Ramsey" or int(ov.get("num_ions", 0)) != 2:
            raise ValueError(f"RID {rid}: not a two-ion S1/2 Ramsey scan")
        pre = f"ndscan.rid_{rid}.points."
        d, ar = h5["datasets"], h5["archive"]
        x = np.asarray(d[pre + "axis_0"][()], float)
        trials = float(ov["num_trials"])
        counts = np.rint(np.vstack([np.asarray(d[pre + f"channel_P_{k}"][()], float) for k in (0, 1, 2)]).T * trials)
        return dict(rid=rid, x=x, counts=counts, ramsey_time_s=float(ov["ramsey_probe_time"]),
                    zeeman_s12_hz=float(ar["lines.Zeeman_S12.freq"][()]),
                    zeeman_d52_hz=float(ar["lines.Zeeman_D52.freq"][()]))


def _nll(theta, x, counts):
    b, C, phc, dl = theta
    a = 2 * np.pi * x + phc
    p1 = np.clip(b + C / 2 * np.cos(a + dl / 2), 1e-6, 1 - 1e-6)
    p2 = np.clip(b + C / 2 * np.cos(a - dl / 2), 1e-6, 1 - 1e-6)
    P2 = p1 * p2
    P0 = (1 - p1) * (1 - p2)
    P1 = np.clip(1 - P0 - P2, 1e-9, 1)
    return -np.sum(counts[:, 0] * np.log(P0) + counts[:, 1] * np.log(P1) + counts[:, 2] * np.log(P2))


def relative_phase(x, counts) -> Dict:
    """Maximum-likelihood relative phase delta (rad) of the two ions' fringes, its 68 % range and the contrast."""
    best = None
    for phc in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        for dl in (0.1, 0.8, 1.6, 2.4):
            q = minimize(_nll, [0.5, 0.9, phc, dl], args=(x, counts), method="L-BFGS-B",
                         bounds=[(0.2, 0.8), (0.0, 1.0), (-10, 20), (0.0, np.pi)])
            if best is None or q.fun < best.fun:
                best = q
    b, C, phc, dl = best.x
    grid = np.linspace(0, np.pi, 91)
    prof = []
    for g in grid:
        q = minimize(lambda t: _nll([t[0], t[1], t[2], g], x, counts), [b, C, phc], method="L-BFGS-B",
                     bounds=[(0.2, 0.8), (0.0, 1.0), (-10, 20)])
        prof.append(q.fun - best.fun)
    inside = grid[np.array(prof) < 0.5]
    return dict(phase_rad=float(dl), phase_low=float(inside.min()), phase_high=float(inside.max()), contrast=float(C))


def ion_splitting_hz() -> Dict:
    """D5/2 ion-ion splitting (Hz) with its one-standard-deviation range, and the S1/2 inputs."""
    short, long_ = ramsey_scan(RID_SHORT), ramsey_scan(RID_LONG)
    fs, fl = relative_phase(short["x"], short["counts"]), relative_phase(long_["x"], long_["counts"])
    t2, t16 = short["ramsey_time_s"], long_["ramsey_time_s"]
    s2 = fs["phase_rad"] / (2 * np.pi * t2)
    s2_err = max(fs["phase_high"] - fs["phase_rad"], fs["phase_rad"] - fs["phase_low"]) / (2 * np.pi * t2)
    branches = sorted({abs(k + sg * fl["phase_rad"] / (2 * np.pi)) / t16 for k in range(BRANCHES) for sg in (1, -1)})
    s12 = min(branches, key=lambda c: abs(c - s2))
    s12_err = max(fl["phase_high"] - fl["phase_rad"], fl["phase_rad"] - fl["phase_low"]) / (2 * np.pi * t16)
    ratio = long_["zeeman_d52_hz"] / long_["zeeman_s12_hz"]
    value, err = s12 * ratio, s12_err * ratio
    return dict(value=float(value), low=float(value - err), high=float(value + err), error=float(err),
                phase_rad=fl["phase_rad"], phase_low=fl["phase_low"], phase_high=fl["phase_high"],
                ratio=float(ratio), lande_ratio=G_D52 / G_S12, s12_hz=float(s12), s12_err_hz=float(s12_err),
                s12_short_hz=float(s2), s12_short_err_hz=float(s2_err),
                short=dict(rid=RID_SHORT, ramsey_time_s=t2, **fs), long=dict(rid=RID_LONG, ramsey_time_s=t16, **fl),
                rids=[RID_SHORT, RID_LONG])
