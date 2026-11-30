"""Single-beam J_z^2 Rabi scans of 18-19 November 2026: Raman intensity noise and unequal illumination.

Runs (``RamanRabiND``, one Raman beam alone, 0-150 pi times in interleaved subsets):
  two ions, 18 Nov: Raman0 RIDs 146168, 146171, 146174, 146177 (four quarter-pi sampling grids); Raman1 RIDs 146180,
      146183 (two of four subsets);
  one ion, 18-19 Nov: Raman0 RIDs 146191, 146194, 146197, 146200; Raman1 RIDs 146203, 146206, 146209, 146212.

Return probability of |-5/2>_x under chi J_z^2 (``jz2_model``):
    P = b + a/256 [100 c(6) + 10 c(12) + 20 c(18)],   c(k) = cos(k w d) cos(k w delta d) exp(-(k w sigma d)^2 / 2),
d the pulse length in nominal pi times (less an offset t0), sigma the fractional shot-to-shot spread of the beam's Rabi
rate (common to the ions) and delta the fractional half-difference of the two ions' rates (static unequal illumination;
zero for one ion). One ion gives sigma; with sigma held at the one-ion value the two-ion scans give delta.

``analyze_raman_intensity_noise`` fits the two-ion scans with a width only (``noise_model``, the curves of Extended Data
Fig. 5a); ``raman_rabi_split`` gives sigma (one ion) and delta (two ions, one-ion sigma held) per beam.
"""
import json

import h5py
import numpy as np
from scipy.optimize import curve_fit

from src.data.disk_cache import disk_cached
from src.analysis.calibrations.jz2_rabi import pool_rabi_points
from src.data.loader import load_experiment

FIGURE_ID = 'methods.fig_error_budget_calibrations'
RID_GROUPS = ((146168, 146171, 146174, 146177), (146180,))
RABI_SETS = {("Raman0", 2): (146168, 146171, 146174, 146177), ("Raman1", 2): (146180, 146183),
             ("Raman0", 1): (146191, 146194, 146197, 146200), ("Raman1", 1): (146203, 146206, 146209, 146212)}
HARMONICS = ((6, 100.0), (12, 10.0), (18, 20.0))


def noise_model(t, omega, sigma, t0, amplitude, baseline):
    d = np.maximum(np.asarray(t)-t0,0)
    return baseline+amplitude*sum(w*np.cos(k*omega*d)*np.exp(-.5*(k*omega*sigma*d)**2)
        for k,w in ((6,100),(12,10),(18,20)))/256


@disk_cached()
def analyze_raman_intensity_noise(figure_id=FIGURE_ID):
    """Width-only fits of the two-ion scans, pooled per beam (Raman0: four grids; Raman1: RID 146180).

    The fit with the lowest reduced chi2 over four starting widths is kept; its covariance is inflated by
    max(1, reduced chi2). Returned per beam: RIDs, fit parameters (omega, sigma, t0, amplitude, baseline), covariance,
    reduced chi2, archived pi time and the pooled points.
    """
    fits = []
    for beam,rids in enumerate(RID_GROUPS):
        points = []; pi_reference = None
        for rid in rids:
            run = load_experiment(rid,figure_id=figure_id,sort_by_axis=False)
            x,y,e,*_ = pool_rabi_points(run)
            with h5py.File(run.file_path) as h:
                if not bool(h['datasets'][f'ndscan.rid_{rid}.completed'][()]):
                    raise ValueError(f'Incomplete Raman calibration {rid}')
                pi = float(h['archive'][f'lines.raman{beam}.pi_time'][()])
                if pi_reference is None: pi_reference = pi
                if not np.isclose(pi,pi_reference,rtol=1e-12,atol=0):
                    raise ValueError('Raman pulse-area timebase changed between interleaved grids')
            points.append((x,y,np.maximum(e,.001)))
        x,y,e = (np.concatenate([p[i] for p in points]) for i in range(3))
        ix = np.argsort(x); x,y,e = x[ix],y[ix],e[ix]
        candidates = []
        for sigma in (.001,.003,.01,.03):
            v,c = curve_fit(noise_model,x,y,p0=[np.pi/6,sigma,0,.98,.5],sigma=e,
                absolute_sigma=True,bounds=([np.pi/7,0,-.2,.2,.1],[np.pi/5,.5,.2,1.1,.9]),maxfev=30000)
            chi = float(np.sum(((y-noise_model(x,*v))/e)**2)/(len(x)-5))
            candidates.append((chi,v,c))
        chi,v,c = min(candidates,key=lambda f:f[0]); c *= max(1,chi)
        fits.append(dict(rid=rids[0],rids=rids,beam=f'Raman{beam}',params=v.tolist(),cov=c.tolist(),
            chi2_red=chi,nominal_pi_time_s=pi_reference,x=x.tolist(),y=y.tolist(),error=e.tolist()))
    return dict(date='2026-11-18',model='Gaussian fractional-intensity spread; covariance inflated by max(1,reduced chi-square)',
        fits=fits)


def jz2_model(d, w, sigma, delta, t0, a, b):
    """Return probability of |-5/2>_x after a single-beam J_z^2 pulse of d nominal pi times (module docstring)."""
    d = np.maximum(np.asarray(d) - t0, 0); out = 0
    for k, wt in HARMONICS:
        out = out + wt * np.cos(k * w * d) * np.cos(k * w * delta * d) * np.exp(-0.5 * (k * w * sigma * d) ** 2)
    return b + a * out / 256


def load_rabi_set(rids, figure_id=FIGURE_ID):
    """Points of the interleaved subsets ``rids`` pooled by pulse length: counts summed over the runs (P_avg times
    trials times ions), binomial error floored at half a count. Returns pulse lengths, probability, error and the
    mean number of trials per point."""
    xs, ks, ns = [], [], []
    for rid in rids:
        with h5py.File(load_experiment(rid, figure_id=figure_id, sort_by_axis=False).file_path, "r") as h:
            d = h["datasets"]; pre = f"ndscan.rid_{rid}.points."
            p = json.loads(json.loads(h["expid"][()])["arguments"]["ndscan_params"])
            ov = {k.rsplit(".", 1)[-1]: v[0]["value"] for k, v in p["overrides"].items()}
            n = int(round(ov.get("n_trials", ov.get("num_trials", 100)))) * int(round(ov["num_ions"]))
            x = d[pre + "axis_0"][()]; y = d[pre + "channel_P_avg"][()]; ok = np.isfinite(x + y)
            xs.append(x[ok]); ks.append(np.rint(y[ok] * n)); ns.append(np.full(ok.sum(), n))
    x, k, n = map(np.concatenate, (xs, ks, ns)); ux = np.unique(np.round(x, 6))
    K = np.array([k[np.isclose(x, u)].sum() for u in ux]); N = np.array([n[np.isclose(x, u)].sum() for u in ux])
    y = K / N; e = np.sqrt(np.clip(y * (1 - y), 0.25 / N, None) / N)
    return ux, y, e, int(N.mean())


def fit_rabi_decay(x, y, e, free, fixed=None):
    """Fit ``jz2_model`` with the parameters ``free`` (among sigma, delta) and ``fixed`` held.

    The rate w is first found on a grid (the phase reaches several hundred radians), then the fit range is widened in
    steps (12, 40, all pi times) so the frequency stays locked. Errors are scaled by sqrt(chi2/dof) when above one.
    """
    fixed = fixed or {}
    names = list(free)

    def f(d, w, t0, a, b, *rest):
        q = dict(zip(names, rest)); q.update(fixed)
        return jz2_model(d, w, q.get("sigma", 0.0), q.get("delta", 0.0), t0, a, b)
    p0r = [dict(sigma=0.003, delta=0.001)[n] for n in names]
    lor = [0.0] * len(names); hir = [0.03] * len(names)
    best = None
    for w0 in np.linspace(np.pi / 6.4, np.pi / 5.6, 4001):
        r = np.sum(((f(x[x < 12], w0, 0, 0.95, 0.5, *p0r) - y[x < 12]) / e[x < 12]) ** 2)
        if best is None or r < best[0]:
            best = (r, w0)
    w0 = best[1]
    for xmax in (12, 40, 151):
        s = x <= xmax
        v, cov = curve_fit(f, x[s], y[s], p0=[w0, 0, 0.95, 0.5, *p0r], sigma=e[s], absolute_sigma=True,
                           bounds=([w0 * 0.98, -0.3, 0.5, 0.2, *lor], [w0 * 1.02, 0.3, 1.1, 0.8, *hir]), maxfev=20000)
        w0 = v[0]; p0r = list(v[4:])
    chi = float(np.sum(((y - f(x, *v)) / e) ** 2)); dof = len(x) - len(v); cov = cov * max(1, chi / dof)
    out = dict(w=float(v[0]), t0=float(v[1]), contrast=float(v[2]), baseline=float(v[3]), chi2=chi, dof=dof)
    for i, n in enumerate(names):
        out[n] = float(v[4 + i]); out[n + "_err"] = float(np.sqrt(cov[4 + i, 4 + i]))
    out.update(fixed)
    return out


@disk_cached()
def raman_rabi_split(figure_id=FIGURE_ID):
    """Per beam (``Raman0``, ``Raman1``): ``one_ion`` Gaussian width sigma (fractional, with error) and
    ``two_ion`` half-difference delta with the one-ion sigma held. ``delta_err_total`` adds in quadrature half the
    change of delta when the held sigma moves by its error."""
    res = {}
    for beam in ("Raman0", "Raman1"):
        x1, y1, e1, n1 = load_rabi_set(RABI_SETS[(beam, 1)], figure_id)
        x2, y2, e2, n2 = load_rabi_set(RABI_SETS[(beam, 2)], figure_id)
        one = fit_rabi_decay(x1, y1, e1, ["sigma"])
        two = fit_rabi_decay(x2, y2, e2, ["delta"], fixed=dict(sigma=one["sigma"]))
        hi = fit_rabi_decay(x2, y2, e2, ["delta"], fixed=dict(sigma=one["sigma"] + one["sigma_err"]))
        lo = fit_rabi_decay(x2, y2, e2, ["delta"], fixed=dict(sigma=max(0, one["sigma"] - one["sigma_err"])))
        two["delta_err_total"] = float(np.hypot(two["delta_err"], abs(hi["delta"] - lo["delta"]) / 2))
        res[beam] = dict(one_ion=dict(rids=RABI_SETS[(beam, 1)], points=len(x1), trials_per_point=n1, gaussian=one),
                         two_ion=dict(rids=RABI_SETS[(beam, 2)], points=len(x2), trials_per_point=n2,
                                      delta_with_one_ion_sigma=two))
    return res
