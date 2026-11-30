"""Deshelving failure probability of the erasure checks at the operating point of the 69 SSB blocks.

Each erasure check removes population from the D5/2 levels that leave the code by a 729 nm deshelving stage on four
lines (``m12_m32``, ``OP``, ``m12_p12``, ``HighOP``), each pulse played twice. The probability that one pulse leaves
population behind is read from the deshelving Rabi calibrations: ``QubitExperiment`` runs with the ``line`` override
set to one of the four lines and a single scan axis over the pulse area in turns (13-26 Nov 2026). Each run is fitted
with

    P(x) = base + (top - base) cos^2(pi (x - dead) / period),

x the pulse area in units of the calibrated pi time of that run (``rabi``; bounds period 0.65-1.4, dead -0.15-0.15,
base 0-0.4, top 0.6-1; errors max(error, 0.003); covariance scaled by max(1, chi2/dof)). A run is used if it has at
least seven finite points spanning x <= 0.3 to x >= 0.7 and the fit converges. The fitted residual includes the
preparation and readout of the calibration, so the failure is an upper estimate of the deshelving failure.

Per block (``src.analysis.benchmarking.ssb_blocks.operating_calibrations``) and line, the latest calibration started before the
block gives the failure of one pulse of the block's own pi time, p = clip(P(x), 0, 1) with x = t_block / (2 t_cal)
(the calibration scans the pulse in turns of 2 pi); two attempts fail with p^2. The failure per line is the
exposure-weighted mean over the blocks. Its one-standard-deviation range is the 15.865 / 84.135 % quantiles of the
exposure-weighted mean over 1000 multivariate-normal draws of each calibration's fit parameters (seed 20261117,
drawn once per calibration; parameters clipped to period 0.65-1.4, dead -0.15-0.15, base 0-0.4, top 0.6-1).
"""
from __future__ import annotations

import base64
import json
from typing import Dict, List, Optional

import h5py
import numpy as np
from scipy.optimize import curve_fit

from config import RAW_DATA_DIR
from src.data.disk_cache import disk_cached

LINES = ("m12_m32", "OP", "m12_p12", "HighOP")
P0 = [1, 0, .005, .995]
BOUNDS = ([.65, -.15, 0, .6], [1.4, .15, .4, 1])
DRAWS, SEED = 1000, 20261117


def rabi(x, period, dead, base, top):
    """Return probability after a deshelving pulse of area x (turns)."""
    return base + (top - base) * np.cos(np.pi * (x - dead) / period) ** 2


def _params(h5):
    """(ndscan parameters, {override name: value}) of a run."""
    p = json.loads(h5["expid"][()])["arguments"]["ndscan_params"]
    if isinstance(p, dict) and "__jsonclass__" in p:
        p = json.loads(base64.b64decode(p["__jsonclass__"][1][0]))
    elif isinstance(p, (str, bytes)):
        p = json.loads(p)
    return p, {k.rsplit(".", 1)[-1]: v[0]["value"] for k, v in p.get("overrides", {}).items()}


def fit_calibration(path) -> Optional[Dict]:
    """Fit of one deshelving Rabi calibration run, or None if the run is not one or does not qualify."""
    with h5py.File(path, "r") as h:
        rid = int(h["rid"][()])
        p, ov = _params(h)
        line = ov.get("line")
        axes = p.get("scan", {}).get("axes", [])
        ds = h["datasets"]
        pre = f"ndscan.rid_{rid}.points."
        if line not in LINES or len(axes) != 1 or not axes[0]["fqn"].endswith(".turns") or pre + "channel_P_avg" not in ds:
            return None
        x, y = ds[pre + "axis_0"][()], ds[pre + "channel_P_avg"][()]
        e = np.maximum(ds[pre + "channel_P_avg_err"][()], .003)
        ok = np.isfinite(x + y + e)
        x, y, e = x[ok], y[ok], e[ok]
        if len(x) < 7 or x.min() > .3 or x.max() < .7:
            return None
        try:
            v, cov = curve_fit(rabi, x, y, p0=P0, sigma=e, absolute_sigma=True, bounds=BOUNDS, maxfev=4000)
        except (RuntimeError, ValueError):
            return None
        chi = float(np.sum(((y - rabi(x, *v)) / e) ** 2) / max(1, len(x) - 4))
        cov = cov * max(1, chi)
        return dict(rid=rid, line=line, start=float(h["start_time"][()]),
                    reference_pi_s=float(h["archive"][f"lines.{line}.pi_time"][()]), fit=v.tolist(), cov=cov.tolist(),
                    chi2_red=chi)


@disk_cached()
def calibrations() -> List[Dict]:
    """Fits of every qualifying deshelving Rabi calibration among the QubitExperiment runs in data/raw, by RID."""
    out = []
    for path in sorted(RAW_DATA_DIR.glob("*-QubitExperiment.h5")):
        c = fit_calibration(path)
        if c is not None:
            out.append(c)
    return out


def _clip_draws(d):
    for i, (lo, hi) in enumerate(zip(*BOUNDS)):
        d[:, i] = np.clip(d[:, i], lo, hi)
    return d


def deshelving_failures(operating=None, cals=None) -> Dict:
    """Two-attempt deshelving failure per line (``LINES``) at the SSB blocks.

    ``operating``: block settings (default ``operating_calibrations()["operating"]``); ``cals``: calibration fits
    (default ``calibrations()``). Returns dict(lines, eps, lower, upper, matched_rids, per_block, calibrations)."""
    if operating is None:
        from src.analysis.benchmarking.ssb_blocks import operating_calibrations
        operating = operating_calibrations()["operating"]
    cals = calibrations() if cals is None else cals
    w = np.array([o["exposure"] for o in operating], float)
    rng = np.random.default_rng(SEED)
    draws, samples, per_block, matched = {}, [], [], set()
    mc_sum = None
    for o in operating:
        ps, mc, used = [], [], []
        for line in LINES:
            cs = [c for c in cals if c["line"] == line and c["start"] <= o["start"]]
            if not cs:
                raise ValueError(f"no deshelving calibration of {line} before RID {o['rid']}")
            c = cs[-1]
            v = np.asarray(c["fit"])
            x = o["deshelve_pi_s"][line] / (2 * c["reference_pi_s"])
            ps.append(float(np.clip(rabi(x, *v), 0, 1)))
            if c["rid"] not in draws:
                draws[c["rid"]] = _clip_draws(rng.multivariate_normal(v, c["cov"], size=DRAWS))
            mc.append(np.clip(rabi(x, *draws[c["rid"]].T), 0, 1))
            used.append(c["rid"])
        samples.append(np.array(ps) ** 2)
        matched.update(used)
        per_block.append(dict(rid=o["rid"], calibration_rids=used, failure=(np.array(ps) ** 2).tolist()))
        term = o["exposure"] * np.array(mc).T ** 2
        mc_sum = term if mc_sum is None else mc_sum + term
    eps = (w / w.sum()) @ np.array(samples)
    lo, hi = np.quantile(mc_sum / w.sum(), [.15865, .84135], axis=0)
    return dict(lines=list(LINES), eps=eps.tolist(), lower=lo.tolist(), upper=hi.tolist(), matched_rids=sorted(matched),
                per_block=per_block, calibrations=[c for c in cals if c["rid"] in matched])
