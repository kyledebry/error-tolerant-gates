"""Common offset of the D5/2 Zeeman carrier from the applied RF frequency during the 69 SSB blocks.

During a block (``GateHistoricalFixedSSB``, RIDs 147781-155626, 20-26 Nov 2026) the RF frequency is held on the
carrier by a Ramsey side-of-fringe servo that starts from the carrier R0 set by the Ramsey measurement before the
block (``ssb.rf`` ``freq``). Per block:

  R0       the block's starting carrier;
  R1       the carrier measured by the first D5/2 Ramsey measurement after the block: a 1 ms Ramsey
           (``RFSpectroscopy``, manifold D52, spectroscopy_type Ramsey, ``ramsey_probe_time`` 1 ms) followed within
           60 s by a 5 ms one, and any further D52 Ramseys that follow within 60 s of each other. The carrier they
           set is the archived ``lines.Zeeman_D52.freq`` of the next run after them (any experiment that archives
           it); its RID is recorded;
  applied  the mean over the block's scan points of (start + end) / 2 of the servo frequency. The servo record
           ``b_servo.shot_trace`` (one row per servo shot: time in ns, side, bright ions, servo frequency) splits into
           scan points at the pauses of more than 1 s between shots. A point's end is the frequency of its last
           shot, its start the end of the previous point (R0 for the first point). Where the servo re-acquired the
           carrier inside a point the trace shows one more pause, at a frequency step of more than 0.5 Hz; where the
           trace has more segments than the block has recorded points, the pauses with the largest frequency steps
           are taken to be inside points;
  offset   (R0 + R1) / 2 - applied: carrier minus applied frequency, for a carrier drifting linearly between the two
           Ramsey measurements.

A block is not used if the first D52 Ramsey after it is a 1 ms Ramsey without the 5 ms one (the carrier was not
measured after the block), or if the Ramsey started more than 1800 s after the block ended (block end: start time of
the block plus the time spanned by its servo trace).

``offset_moments``: mean of the offsets and its standard error (block-to-block scatter), the mean square of the
offset, and the mean square with the noise of the two carrier measurements removed. The noise of the mean of two
Ramsey carriers is taken as ``RAMSEY_NOISE_HZ2`` = 0.5 Hz^2 (about 1 Hz per Ramsey fit), a stated model value: the
run files do not hold an uncertainty of the carrier fit. Uncertainty of the mean square: sampling of the block scatter
(sqrt(2 / N)) and 50 % of the noise subtraction, in quadrature.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Dict, List

import h5py
import numpy as np

from config import RAW_DATA_DIR
from src.data.disk_cache import disk_cached
from src.data.loader import fetch_experiment

SELECTION_FILE = "data/inputs/ssb_selection.json"
SEGMENT_PAUSE_S = 1.0
RAMSEY_CHAIN_S = 60.0
MAX_GAP_S = 1800.0
RAMSEY_NOISE_HZ2 = 0.5


def _overrides(h5) -> Dict:
    params = json.loads(h5["expid"][()])["arguments"]["ndscan_params"]
    params = json.loads(params) if isinstance(params, (str, bytes)) else params
    return {k.rsplit(".", 1)[-1]: v[0]["value"] for k, v in params.get("overrides", {}).items()}


@lru_cache(maxsize=1)
def _runs() -> Dict[int, Dict]:
    """RID -> path, start time, D52 Ramsey probe time (None if not a D52 Ramsey) and archived Zeeman carrier of every
    run in data/raw."""
    out = {}
    for path in RAW_DATA_DIR.glob("*.h5"):
        rid = int(path.name.split("-")[0])
        with h5py.File(path, "r") as h5:
            ar = h5["archive"] if "archive" in h5 else {}
            probe = None
            if path.name.endswith("-RFSpectroscopy.h5"):
                ov = _overrides(h5)
                if ov.get("manifold") == "D52" and ov.get("spectroscopy_type") == "Ramsey":
                    probe = float(ov.get("ramsey_probe_time", np.nan))   # NaN: probe time scanned
            out[rid] = dict(start=float(h5["start_time"][()]) if "start_time" in h5 else None, ramsey_probe_s=probe,
                            carrier_hz=float(ar["lines.Zeeman_D52.freq"][()]) if "lines.Zeeman_D52.freq" in ar else None)
    return out


def servo_applied(rid: int) -> Dict:
    """Starting carrier R0, per-point servo start and end frequencies, their mean ``applied`` and the block end."""
    with h5py.File(fetch_experiment(rid), "r") as h5:
        d = h5["datasets"]
        trace = np.asarray(d["b_servo.shot_trace"][()])
        r0 = float(json.loads(d["ssb.rf"][()])["freq"])
        points = len(d[f"ndscan.rid_{rid}.points.axis_0"][()])
        start_time = float(h5["start_time"][()])
    t = trace[:, 0] * 1e-9
    pauses = np.flatnonzero(np.diff(t) > SEGMENT_PAUSE_S)
    extra = len(pauses) + 1 - points
    if extra > 0:
        step = np.abs(trace[pauses + 1, 3] - trace[pauses, 3])
        pauses = np.sort(pauses[np.argsort(-step, kind="stable")[extra:]])
    end = np.array([trace[s[-1], 3] for s in np.split(np.arange(len(t)), pauses + 1)])
    start = np.r_[r0, end[:-1]]
    return dict(r0=r0, start_hz=start.tolist(), end_hz=end.tolist(), applied=float(np.mean((start + end) / 2)),
                end_time=start_time + float(t[-1] - t[0]))


def next_carrier(rid: int, after: float) -> Dict:
    """The first D52 Ramsey measurement after block ``rid`` (RIDs of its runs, start time) and the carrier R1 it set
    (None if it is a 1 ms Ramsey without the 5 ms one)."""
    runs = _runs()
    later = sorted(k for k in runs if k > rid)
    first = next(k for k in later if runs[k]["ramsey_probe_s"] is not None)
    if not np.isclose(runs[first]["ramsey_probe_s"], 1e-3, rtol=0, atol=1e-9):
        raise ValueError(f"RID {rid}: the first Ramsey after the block is not a 1 ms Ramsey")
    chain = [first]
    for k in later[later.index(first) + 1:]:
        if runs[k]["ramsey_probe_s"] is not None and runs[k]["start"] - runs[chain[-1]]["start"] < RAMSEY_CHAIN_S:
            chain.append(k)
        elif runs[k]["ramsey_probe_s"] is not None or (runs[k]["start"] is not None
                                                        and runs[k]["start"] - runs[chain[-1]]["start"] > RAMSEY_CHAIN_S):
            break
    out = dict(ramsey_rids=chain, ramsey_start=runs[first]["start"], gap_s=runs[first]["start"] - after)
    if not any(np.isclose(runs[k]["ramsey_probe_s"], 5e-3, rtol=0, atol=1e-9) for k in chain):
        return dict(out, r1=None, carrier_rid=None)
    reader = next(k for k in later[later.index(chain[-1]) + 1:]
                  if runs[k]["ramsey_probe_s"] is None and runs[k]["carrier_hz"] is not None)
    return dict(out, r1=runs[reader]["carrier_hz"], carrier_rid=reader)


@disk_cached(SELECTION_FILE)
def block_offsets() -> List[Dict]:
    """Per selected block: rid, r0, r1, applied, offset (Hz), gap_s, the Ramsey and carrier RIDs, and ``skip``
    (reason) for the blocks that are not used."""
    from src.analysis.benchmarking.ssb_blocks import block_rids

    out = []
    for rid in block_rids():
        s = servo_applied(rid)
        n = next_carrier(rid, s["end_time"])
        row = dict(rid=rid, r0=s["r0"], applied=s["applied"], r1=n["r1"], gap_s=n["gap_s"],
                   ramsey_rids=n["ramsey_rids"], carrier_rid=n["carrier_rid"], points=len(s["end_hz"]))
        if n["gap_s"] > MAX_GAP_S:
            row["skip"] = f"next Ramsey {n['gap_s']:.0f} s after the block"
        elif n["r1"] is None:
            row["skip"] = "no carrier measured after the block"
        else:
            row.update(offset=0.5 * (s["r0"] + n["r1"]) - s["applied"], servo_hz=s["applied"] - s["r0"])
        out.append(row)
    return out


def offset_moments(noise_hz2: float = RAMSEY_NOISE_HZ2) -> Dict:
    """Moments of the common offset over the used blocks (module docstring)."""
    rows = block_offsets()
    x = np.array([r["offset"] for r in rows if "skip" not in r])
    n = len(x)
    mean = float(x.mean())
    var = float(x.var(ddof=1))
    ms_all = var + mean ** 2
    return dict(blocks=n, blocks_skipped=len(rows) - n, mean_hz=mean, mean_err_hz=float(np.sqrt(var / n)),
                mean_square_all_scatter_hz2=ms_all, mean_square_hz2=ms_all - noise_hz2,
                mean_square_low_hz2=mean ** 2, mean_square_high_hz2=ms_all,
                mean_square_err_hz2=float(np.hypot(ms_all * np.sqrt(2 / n), 0.5 * noise_hz2)),
                ramsey_noise_hz2=noise_hz2, per_block=rows)
