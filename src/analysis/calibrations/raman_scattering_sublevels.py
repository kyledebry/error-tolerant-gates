"""Six-sublevel Raman scattering scans of 13 and 18 November 2026 (``RamanScattering``, both beams on one D5/2
sublevel m for a variable time, bright fraction measured).

13 Nov: RIDs 136521, 136528, 136565, 136567, 136569, 136571 (one scan per sublevel). 18 Nov: RIDs 145871-145976, six
interleaved short runs per sublevel (``NOV18_RID_GROUPS``), pooled at each exposure.

Each sublevel is fitted with a free-asymptote exponential (``bright_curve``); its initial bright-loss slope per
surviving D5/2 population, less the natural D5/2 decay (lifetime fit of RID 106701, ``src.analysis.calibrations.d52_lifetime``), is the
optical loss rate. ``scattering_constant`` combines the two sets into the loss rate per unit Raman coupling that the
SSB budget uses.
"""
from dataclasses import dataclass, asdict, field
import numpy as np
import h5py
from scipy.optimize import curve_fit
from src.data.disk_cache import disk_cached
from src.analysis.calibrations.d52_lifetime import d52_lifetime
from src.data.loader import load_experiment
from src.analysis.calibrations.raman_scattering import BRANCHING_RATIO_DETECTED, P32_LIFETIME_S, raman_detuning_hz
import json

RIDS = (136521,136528,136565,136567,136569,136571)
# Acquisition-order cutoff, including the point during which one ion was lost.
# RID136521: P2 drops .37 -> .10 at point 6, then remains zero; the scan is ordered.
ION_LOSS_CUTOFF = {136521: 5}


def bright_curve(t, gamma, p0, pinf):
    return pinf-(pinf-p0)*np.exp(-gamma*np.asarray(t))


@dataclass
class SublevelScattering:
    rid: int
    m_j: float
    t_durations: np.ndarray
    p_avg: np.ndarray
    p_avg_err: np.ndarray
    params: np.ndarray
    covariance: np.ndarray
    gamma_s: float
    gamma_s_err: float
    gamma_scat: float
    gamma_scat_err: float
    reduced_chi2: float


@dataclass
class SublevelScatteringResult:
    states: dict
    pi_times_s: tuple
    two_pi_time_s: float
    detuning_hz: float = field(default_factory=lambda: raman_detuning_hz("benchmarking"))
    p32_lifetime_s: float = P32_LIFETIME_S
    branching_ratio_detected: float = BRANCHING_RATIO_DETECTED

    def to_dict(self):
        def arrays(o):
            if isinstance(o,np.ndarray):return o.tolist()
            if isinstance(o,dict):return {k:arrays(v) for k,v in o.items()}
            return o
        return dict(detuning_hz=self.detuning_hz, pi_times_s=self.pi_times_s,
                    ion_loss_exclusions={str(rid):dict(first_excluded_index=i,
                        reason='Ion lost during this point; exclude it and all subsequent acquisitions')
                        for rid,i in ION_LOSS_CUTOFF.items() if rid in {st.rid for st in self.states.values()}},
                    branching_ratio_detected=self.branching_ratio_detected,
                    model='Free-asymptote exponential; initial slope per surviving D5/2 population; natural decay subtracted; covariance inflated by max(1,reduced chi-square)',
                    states={str(m):arrays(asdict(st)) for m,st in self.states.items()})


def analyze_nov13_scattering(figure_id):
    lifetime=d52_lifetime(figure_id).tau
    states={}
    for rid in RIDS:
        run=load_experiment(rid,figure_id=figure_id)
        with h5py.File(run.file_path) as h:
            expid=json.loads(h['expid'][()].decode())
            nd=json.loads(expid['arguments']['ndscan_params'])
            override=nd['overrides']['raman_scattering.RamanScattering.qubit_state'][0]['value']
            m=float(override)-2.5
            ds=h['datasets'];pre=f'ndscan.rid_{rid}.points.'
            t=ds[pre+'axis_0'][()];y=ds[pre+'channel_P_avg'][()]
            e=np.maximum(ds[pre+'channel_P_avg_err'][()],.005)
            pi=tuple(float(h['archive'][f'lines.raman{i}.pi_time'][()]) for i in (0,1))
        if rid in ION_LOSS_CUTOFF:
            stop=ION_LOSS_CUTOFF[rid]
            t,y,e=t[:stop],y[:stop],e[:stop]
        p,cov=curve_fit(bright_curve,t,y,p0=[8,.001,1],sigma=e,absolute_sigma=True,
                        bounds=([0,0,.1],[1000,.3,1]),maxfev=5000)
        chi=float(np.sum(((y-bright_curve(t,*p))/e)**2)/max(1,len(t)-3))
        cov*=max(1,chi)
        g,p0,pinf=p
        rate=g*(pinf-p0)/(1-p0)-1/lifetime
        grad=np.array([(pinf-p0)/(1-p0),g*(pinf-1)/(1-p0)**2,g/(1-p0)])
        err=float(np.sqrt(max(0,grad@cov@grad)))
        states[m]=SublevelScattering(rid,m,t,y,e,p,cov,float(rate),err,
                    float(rate/BRANCHING_RATIO_DETECTED),err/BRANCHING_RATIO_DETECTED,chi)
    return SublevelScatteringResult(states,pi,2/(1/pi[0]+1/pi[1]))


NOV18_RID_GROUPS = tuple(tuple(range(first, first+16, 3))
    for first in (145871, 145889, 145907, 145925, 145943, 145961))


def analyze_nov18_scattering(figure_id):
    """Pool the six interleaved short runs per sublevel at each exposure.

    Equal shot counts in each run: average populations, propagate the independent
    reported probability errors, then apply the same 0.005 error floor and
    free-asymptote exponential fit as the archived November 18 budget analysis.
    """
    import base64
    lifetime = d52_lifetime(figure_id).tau
    states = {}
    reference_pi = None
    for rids in NOV18_RID_GROUPS:
        rows = []; m = None
        for rid in rids:
            run = load_experiment(rid, figure_id=figure_id)
            with h5py.File(run.file_path) as h:
                nd = json.loads(h['expid'][()])['arguments']['ndscan_params']
                if isinstance(nd, dict):
                    nd = json.loads(base64.b64decode(nd['__jsonclass__'][1][0]))
                elif isinstance(nd, str): nd = json.loads(nd)
                ov = {k.rsplit('.',1)[-1]:v[0]['value'] for k,v in nd['overrides'].items()}
                state_m = float(ov['qubit_state'])-2.5
                if m is not None and m != state_m: raise ValueError('Mixed sublevels in scattering group')
                m = state_m
                if ov['trials'] != 100: raise ValueError('Pooling requires equal 100-shot runs')
                pi = tuple(float(h['archive'][f'lines.raman{i}.pi_time'][()]) for i in (0,1))
                if reference_pi is None: reference_pi = pi
                np.testing.assert_allclose(pi, reference_pi, rtol=1e-12)
                pre = f'ndscan.rid_{rid}.points.'; ds = h['datasets']
                rows.extend(zip(ds[pre+'axis_0'][()], ds[pre+'channel_P_avg'][()],
                    ds[pre+'channel_P_avg_err'][()]))
        data = np.array(rows); t = np.unique(data[:,0])
        y = np.array([data[data[:,0] == x,1].mean() for x in t])
        e = np.maximum(.005, [np.sqrt(np.sum(data[data[:,0] == x,2]**2))/sum(data[:,0] == x) for x in t])
        p, cov = curve_fit(bright_curve,t,y,p0=[8,.001,1],sigma=e,absolute_sigma=True,
            bounds=([0,0,.1],[1000,.3,1]),maxfev=5000)
        chi = float(np.sum(((y-bright_curve(t,*p))/e)**2)/(len(t)-3)); cov *= max(1,chi)
        g,p0,pinf = p; rate = g*(pinf-p0)/(1-p0)-1/lifetime
        grad = np.array([(pinf-p0)/(1-p0), g*(pinf-1)/(1-p0)**2, g/(1-p0)])
        error = float(np.sqrt(max(0,grad@cov@grad)))
        states[m] = SublevelScattering(rids[0],m,t,y,e,p,cov,float(rate),error,
            float(rate/BRANCHING_RATIO_DETECTED),error/BRANCHING_RATIO_DETECTED,chi)
    return SublevelScatteringResult(states,reference_pi,2/(1/reference_pi[0]+1/reference_pi[1]))


def sublevel_weight(m_j):
    """Relative bright-loss rate of sublevel m under the two Raman beams, 1/4 + m^2/15: the optical loss rate of
    sublevel m is kappa (1/4 + m^2/15) with one constant kappa for all sublevels."""
    return 0.25 + m_j ** 2 / 15


def coupling_sum_rad_s(pi_times_s):
    """Sum of the two beams' J_z^2 couplings chi_b = pi / (2 t_pi,b) (rad/s) at the scan's archived pi times."""
    return float(sum(np.pi / (2 * t) for t in pi_times_s))


@disk_cached()
def scattering_constant(figure_id=None):
    """Loss rate per unit Raman coupling, kappa / (chi_0 + chi_1), from the 13 and 18 Nov sets.

    Per set: kappa_m = (optical loss rate of sublevel m) / ``sublevel_weight(m)``, combined over the six sublevels by
    inverse variance, divided by the set's own coupling sum (``coupling_sum_rad_s`` of its archived beam pi times).
    The two sets are combined by inverse variance. Returns the per-set kappa, its error and coupling sum, and the
    combined ratio with its error (1/s per rad/s, i.e. per radian of single-beam J_z^2 area)."""
    sets = []
    for name, result in (("13nov", analyze_nov13_scattering(figure_id)), ("18nov", analyze_nov18_scattering(figure_id))):
        k = np.array([st.gamma_s / sublevel_weight(st.m_j) for st in result.states.values()])
        dk = np.array([st.gamma_s_err / sublevel_weight(st.m_j) for st in result.states.values()])
        iw = dk ** -2.0
        kappa, kappa_err = float(iw @ k / iw.sum()), float(iw.sum() ** -0.5)
        chi = coupling_sum_rad_s(result.pi_times_s)
        sets.append(dict(set=name, rids=sorted(st.rid for st in result.states.values()), kappa_s_inv=kappa,
                         error_s_inv=kappa_err, coupling_sum_rad_s=chi, ratio=kappa / chi, ratio_error=kappa_err / chi))
    r = np.array([x["ratio"] for x in sets]); dr = np.array([x["ratio_error"] for x in sets])
    return dict(sets=sets, ratio=float((r / dr ** 2).sum() / (dr ** -2.0).sum()), ratio_error=float((dr ** -2.0).sum() ** -0.5))
