"""Line-synchronous Zeeman frequency modulation with the 60 Hz feed-forward on: two line-triggered Ramsey sweeps of
19 Nov 2026 (48 ``FF60RamseyCheck`` runs, RIDs 146987-147042, 24 delays over one mains cycle each), reduced to
Zeeman frequency offsets and fitted with the 60 Hz fundamental alone and with its 120 and 180 Hz harmonics."""
import json

import h5py
import numpy as np
from scipy.optimize import curve_fit

from config import RAW_DATA_DIR
from src.data.disk_cache import disk_cached

FIRST_RID, LAST_RID = 146987, 147042
PROBE_S = 0.002
LINE_HZ = 60


def design(times_s, harmonics):
    phase = 2 * np.pi * LINE_HZ * np.asarray(times_s)
    return np.column_stack([np.ones_like(phase)] + [
        component(order * phase)
        for order in harmonics for component in (np.sin, np.cos)
    ])


def read_scan(path):
    rid = int(path.name.split("-")[0])
    with h5py.File(path) as run:
        params = json.loads(json.loads(run["expid"][()])["arguments"]["ndscan_params"])
        overrides = params["overrides"]
        prefix = "ff60_ramsey_check.FF60RamseyCheck."
        delay = overrides[prefix + "line_trigger_delay"][0]["value"]
        mode = overrides[prefix + "ff60_mode"][0]["value"]
        archive = run["archive"]
        enabled = bool(archive["rf.ff60.enable"][()]) if mode == -1 else mode == 1
        if not enabled:
            raise ValueError(f"Expected feed-forward enabled for RID {rid}")
        data = run["datasets"]
        prefix = f"ndscan.rid_{rid}.points."
        return dict(
            rid=rid, delay_s=delay,
            reference_hz=float(archive["lines.Zeeman_D52.freq"][()]),
            feed_forward=dict(
                amplitude_hz=float(archive["rf.ff60.amp_hz"][()]),
                phase_rad=float(archive["rf.ff60.phase_rad"][()]),
                frequency_hz=float(archive["rf.ff60.freq_hz"][()]),
            ),
            time_s=float(np.asarray(data["rf.line_trigger_elapsed_mu"][()]).ravel()[-1]) * 1e-9 + PROBE_S / 2,
            pi_time_s=float(run["archive/lines.Zeeman_D52.pi_time"][()]),
            detuning=data[prefix + "axis_0"][()],
            population=data[prefix + "channel_P_avg"][()],
            uncertainty=np.maximum(data[prefix + "channel_P_avg_err"][()], 1e-3),
        )


def ramsey_feed_forward_hz(times_s, settings, probe_s):
    """Mean frequency correction over a Ramsey window centered at each time."""
    frequency = settings["frequency_hz"]
    phase = 2 * np.pi * frequency * np.asarray(times_s) + settings["phase_rad"]
    return settings["amplitude_hz"] * np.sinc(frequency * probe_s) * np.sin(phase)


def ramsey_return(detuning, pi_time_s):
    z = 2 * detuning * pi_time_s
    scale = np.sqrt(1 + z**2)
    cosine = np.cos(np.pi / 4 * scale)
    sine = np.sin(np.pi / 4 * scale) / scale
    phase = np.exp(1j * np.pi * detuning * PROBE_S)
    return np.abs((cosine + 1j * z * sine)**2 * phase + sine**2 * phase.conj())**10


def fit_centers(scans):
    x, y, error = (np.concatenate([scan[key] for scan in scans])
                   for key in ("detuning", "population", "uncertainty"))
    pi_time_s = scans[0]["pi_time_s"]

    def model(x, center, split, amplitude, background):
        offset = center - x
        return background + amplitude * (
            ramsey_return(offset + split / 2, pi_time_s)
            + ramsey_return(offset - split / 2, pi_time_s)
        ) / 2

    candidates = [
        curve_fit(model, x, y, p0=[0, split, 1, 0], sigma=error,
                  bounds=([-120, 0, 0, -.5], [120, 250, 1.5, .5]), maxfev=4000)[0]
        for split in (0, 40, 80)
    ]
    best = min(candidates, key=lambda p: np.sum(((y - model(x, *p)) / error)**2))
    points = []
    for scan in scans:
        center, covariance = curve_fit(
            lambda x, center: model(x, center, *best[1:]),
            scan["detuning"], scan["population"], p0=[0], sigma=scan["uncertainty"],
            absolute_sigma=True, bounds=([-120], [120]),
        )
        points.append(dict(rid=scan["rid"], delay_s=scan["delay_s"],
                           time_s=scan["time_s"], offset_hz=center[0],
                           error_hz=np.sqrt(covariance[0, 0])))
    return points


def pool_delay_points(points):
    """Combine repeated Zeeman frequency estimates at each programmed delay."""
    groups = {}
    for point in points:
        groups.setdefault(point["delay_s"], []).append(point)

    pooled = []
    for group in groups.values():
        errors = np.array([point["error_hz"] for point in group])
        weights = errors**-2
        pooled.append(dict(
            time_s=np.average([point["time_s"] for point in group], weights=weights),
            offset_hz=np.average([point["offset_hz"] for point in group], weights=weights),
            error_hz=1 / np.sqrt(weights.sum()),
        ))
    return pooled


def reduce_scans(paths):
    scans = [read_scan(path) for path in sorted(paths)]
    if len(scans) != 48 or scans[0]["rid"] != 146987 or scans[-1]["rid"] != 147042:
        raise ValueError("Expected all 48 line-harmonic Ramsey scans (RIDs 146987-147042)")
    points = fit_centers(scans)
    times, offsets, errors = (np.array([point[key] for point in points])
                              for key in ("time_s", "offset_hz", "error_hz"))
    fits = {}
    for label, harmonics in (("fundamental", (1,)), ("harmonics", (1, 2, 3))):
        weighted = design(times, harmonics) / errors[:, None]
        coefficients = np.linalg.lstsq(weighted, offsets / errors, rcond=None)[0]
        fits[label] = dict(
            harmonics=harmonics, coefficients_hz=coefficients.tolist(),
            chi2=float(np.sum((offsets / errors - weighted @ coefficients)**2)),
            dof=len(points) - len(coefficients),
        )
    feed_forward = scans[0]["feed_forward"]
    reference_hz = scans[0]["reference_hz"]
    if any(s["feed_forward"] != feed_forward or s["reference_hz"] != reference_hz for s in scans):
        raise ValueError("Expected a common reference frequency and feed-forward table")
    return dict(probe_s=PROBE_S, line_hz=LINE_HZ,
                reference_hz=reference_hz, feed_forward=feed_forward, points=points, fits=fits)


@disk_cached()
def line_noise_calibration():
    """``reduce_scans`` of the 48 FF60RamseyCheck runs RIDs 146987-147042 in data/raw."""
    paths = sorted(p for p in RAW_DATA_DIR.glob("*-FF60RamseyCheck.h5")
                   if FIRST_RID <= int(p.name.split("-")[0]) <= LAST_RID)
    return reduce_scans(paths)
