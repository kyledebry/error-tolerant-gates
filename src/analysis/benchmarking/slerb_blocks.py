"""Per-scan-point counts of the SLERB runs (ARTIQ ``GateSLERB``), reduced from the HDF5 run files.

Which runs belong to the quoted series and to the gate-free comparison is listed in
``data/inputs/slerb_selection.json``; every recorded scan point of a listed block is counted.

Datasets read per scan point i of run RID:
  ``ndscan.rid_<RID>.points.channel_Trial_outcomes``[i]: per-trial outcome (0 = both ions bright,
      1 = otherwise, 3 = rejected by the final erasure detection);
  ``slerb.program.<i>`` (JSON): the sequence played, with ``l`` (number of random Cliffords) and per
      trial the entangling-gate count ``n_gates`` and the expected readout ``expected_bright`` (number
      of ions bright for an error-free sequence; 2 in these runs), or for a gate-free point the number of units
      ``n`` (one RF pulse and one leakage check each, no entangling gate);
  ``ssb.final_bright_counts.<i>``: per-trial number of ions bright in the final readout.

A trial is attempted if it has an outcome and accepted if the final erasure detection did not reject
it (outcome 0 or 1). Accepted trials of a SLERB point are classified from the final readout: as
expected = survived, the other both-or-neither value = logical flip, one ion bright = leakage. A
gate-free point counts its accepted trials with outcome 1 as wrong.
"""

from __future__ import annotations

import json
from typing import Dict, List

import h5py
import numpy as np

from config import DATA_DIR
from src.data.disk_cache import disk_cached
from src.data.loader import fetch_experiment

SERIES_FILE = "data/inputs/slerb_selection.json"


def load_selection() -> Dict:
    with open(DATA_DIR.parent / SERIES_FILE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _program(datasets, i: int) -> Dict:
    raw = datasets[f"slerb.program.{i}"][()]
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)


def _outcomes(datasets, rid: int) -> np.ndarray:
    if any(k.startswith("ssb.ion_loss_stop.") for k in datasets):
        raise ValueError(f"RID {rid}: the run stopped on ion loss; its points need an explicit selection")
    return np.asarray(datasets[f"ndscan.rid_{rid}.points.channel_Trial_outcomes"][()])


def block_points(rid: int) -> List[Dict]:
    """One record per scan point of a SLERB block: l, attempted, accepted, survived, flip, leak and the
    summed entangling-gate counts of the accepted and of the attempted trials."""
    points = []
    with h5py.File(fetch_experiment(rid), "r") as h5:
        d = h5["datasets"]
        outcomes = _outcomes(d, rid)
        for i in range(len(outcomes)):
            prog = _program(d, i)
            info = prog["trials_info"]
            o = outcomes[i][: len(info)]
            bright = np.asarray(d[f"ssb.final_bright_counts.{i}"][()])[: len(info)]
            expected = np.array([t["expected_bright"] for t in info])
            gates = np.array([t["n_gates"] for t in info])
            att = o >= 0
            acc = att & (o <= 1)
            points.append(dict(rid=rid, point=i, l=int(prog["l"]), attempted=int(att.sum()), accepted=int(acc.sum()),
                               survived=int((acc & (bright == expected)).sum()),
                               flip=int((acc & (bright == 2 - expected)).sum()),
                               leak=int((acc & (bright == 1)).sum()),
                               gates_accepted=int(gates[acc].sum()), gates_attempted=int(gates[att].sum())))
    return points


def gate_free_points(rid: int) -> List[Dict]:
    """One record per scan point of a gate-free comparison run: arm (``dense``: a leakage check after every
    unit), number of units n, attempted, accepted and wrong trials."""
    points = []
    with h5py.File(fetch_experiment(rid), "r") as h5:
        d = h5["datasets"]
        outcomes = _outcomes(d, rid)
        for i in range(len(outcomes)):
            prog = _program(d, i)
            o = outcomes[i][: len(prog["trials_info"])]
            att = o >= 0
            acc = att & (o <= 1)
            every = int(prog.get("check_every", 1))
            points.append(dict(rid=rid, point=i, arm="dense" if every == 1 else f"every_{every}", n=int(prog["n"]),
                               attempted=int(att.sum()), accepted=int(acc.sum()), wrong=int((acc & (o == 1)).sum())))
    return points


@disk_cached(SERIES_FILE)
def series_points(series: str) -> List[Dict]:
    """Point records of every block of a series, in the block order of the selection file."""
    return [p for rid in load_selection()["series"][series]["blocks"] for p in block_points(rid)]


@disk_cached(SERIES_FILE)
def gate_free_cells(series: str) -> List[Dict]:
    """Gate-free comparison of a series pooled per (arm, n) over every recorded point (the runs recorded
    n = 0, 8, 16 and 24)."""
    sel = load_selection()["series"][series]["gate_free"]
    cells: Dict = {}
    for rid in sel["rids"]:
        for p in gate_free_points(rid):
            c = cells.setdefault((p["arm"], p["n"]), dict(arm=p["arm"], n=p["n"], wrong=0, accepted=0, attempted=0))
            for k in ("wrong", "accepted", "attempted"):
                c[k] += p[k]
    return [cells[k] for k in sorted(cells)]
