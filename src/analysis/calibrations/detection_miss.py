"""Single-ion fluorescence miss probability of the two-bright-ion readout.

Runs: ErasureSPAMTesting RIDs 145985, 145988, 145991, 145994 (18 Nov 2026), two ions prepared bright (prepared_state
0), 10000 trials each. Each run stores the photon-count histogram of its readout (``datasets/pmt_hist``, bin k = k
counts, detection time ``time.detect_2br``) and the count thresholds in force (archive ``num.thresh_1br``,
``num.thresh_2br``). Summed over the four runs, a shot with at most ``thresh_1br`` counts reads no ion bright, a shot
above ``thresh_1br`` and at most ``thresh_2br`` reads one ion bright (one of the two bright ions missed), a shot above
``thresh_2br`` reads both bright. The single-ion miss probability is p1 = missed / (2 shots), with the Poisson error
sqrt(missed) / (2 shots); the shots read as no ion bright are reported separately.
"""
from __future__ import annotations

from typing import Dict

import h5py
import numpy as np

from src.data.loader import fetch_experiment

RIDS = (145985, 145988, 145991, 145994)


def _run(rid: int) -> Dict:
    with h5py.File(fetch_experiment(rid), "r") as h5:
        ar = h5["archive"]
        return dict(hist=np.asarray(h5["datasets"]["pmt_hist"][()], np.int64),
                    thresh_1br=int(ar["num.thresh_1br"][()]), thresh_2br=int(ar["num.thresh_2br"][()]),
                    detect_2br_s=float(ar["time.detect_2br"][()]))


def single_ion_miss(rids=RIDS) -> Dict:
    """Summed histogram counts below / between / above the thresholds and the single-ion miss probability p1."""
    runs = [_run(r) for r in rids]
    keys = ("thresh_1br", "thresh_2br", "detect_2br_s")
    if len({tuple(r[k] for k in keys) for r in runs}) != 1:
        raise ValueError("the runs used different readout thresholds or detection times")
    hist = np.sum([r["hist"] for r in runs], axis=0)
    t1, t2 = runs[0]["thresh_1br"], runs[0]["thresh_2br"]
    shots = int(hist.sum())
    none = int(hist[: t1 + 1].sum())
    missed = int(hist[t1 + 1: t2 + 1].sum())
    both = int(hist[t2 + 1:].sum())
    return dict(rids=list(rids), shots=shots, no_bright=none, missed=missed, both_bright=both,
                p1=missed / (2 * shots), p1_err=float(np.sqrt(missed)) / (2 * shots),
                thresholds=dict(thresh_1br=t1, thresh_2br=t2, detect_2br_s=runs[0]["detect_2br_s"]))
