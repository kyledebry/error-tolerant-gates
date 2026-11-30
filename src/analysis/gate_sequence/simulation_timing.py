"""Channel-specific integration intervals from the accepted-trial pulse timeline.

The programmed loop duration sets the continuous calibrated force envelope.
DMA playback tails and hardware writes remain on the wall clock, including
when the force is zero. The 100 ns held/quantized waveform is not substituted
for the smooth-envelope approximation used by the isolated error models.
"""

from copy import deepcopy
from functools import lru_cache
import hashlib

from config import DATA_DIR
from src.analysis.gate_sequence.pulse_timeline import (DETECTION_TIMES_FILE, REFERENCE_DATASET_SOURCES, build_timeline,
                                              load_gate_params)
from src.data.loader import load_experiment

MODEL = "accepted-trial-hardware-timeline-v1"
PULSE_TIME_KEY = "logical_qubit_gate.LogicalQubitGate.pulse_time"


def run_timing(run) -> dict:
    """Integration intervals of the accepted-trial timeline of ``run`` (calibration values of RID 107669,
    ``pulse_timeline.reference_datasets``)."""
    p = load_gate_params(run)
    tl = build_timeline(p)
    shaped = [q for q in tl.pulses if q.label in ("gate half 1", "gate half 2")]
    square = [q for q in tl.pulses if q.section == "Logical entangling gate" and q.lane == "Raman 1"]
    encode = next(q for q in tl.pulses if q.section == "Encode")
    decode = next(q for q in tl.pulses if q.section == "Decode")
    correction = next(q for q in tl.pulses if q.label == "Jz² corr.")
    parity = next(q for q in tl.pulses if q.section == "Parity analysis" and q.lane == "Raman 0")
    return dict(model=MODEL, source_rid=int(run.rid), dataset_calibration_rid=107669,
        dataset_source_rids=[rid for rid, _, _ in REFERENCE_DATASET_SOURCES],
        detection_times_sha256=hashlib.sha256((DATA_DIR.parent / DETECTION_TIMES_FILE).read_bytes()).hexdigest(),
        calibration_transfer="Calibration values of RID 107669 (look-up tables of RIDs 107658/107659, pi times and amplitude archived by RID 107671, measured detection times); each operating RID supplies its own loop time and correction angle",
        nominal_loop_s=p.pulse_time, dma_loop_s=shaped[0].duration,
        dma_tail_s=shaped[0].duration-p.pulse_time,
        between_dma_s=shaped[1].start-shaped[0].end,
        force_gap_s=shaped[1].start-shaped[0].start-p.pulse_time,
        dma_span_s=shaped[1].end-shaped[0].start,
        force_span_s=shaped[1].start-shaped[0].start+p.pulse_time,
        square_beam_loop_s=square[0].duration,
        compensation_s=correction.duration, parity_raman_s=parity.duration,
        gate_section_s=correction.end-square[0].start,
        storage_s=decode.start-encode.end,
        logical_s=decode.end-encode.start, rf_pi_calibration_s=p.rf_pi,
        rf_pi_playback_s=next(q.duration for q in tl.pulses if q.label == "π"),
        correction_delay_s=correction.start-square[1].end,
        approximation="Continuous intended force envelope over nominal_loop_s; zero-force DMA tails retained in wall-clock separations; no DAC/FTW quantization model")


def retimed_run(rid: int, pulse_time_s: float, figure_id=None):
    """Copy of gate run ``rid`` with its loop duration replaced; every other setting is retained."""
    run = deepcopy(load_experiment(rid, figure_id=figure_id))
    run.params[PULSE_TIME_KEY] = float(pulse_time_s)
    return run


@lru_cache(maxsize=4)
def gate_timing(rid=107669):
    # Population scans vary the correction angle; their matched parity run
    # supplies the Bell-state operating point, with the same loop duration.
    operating_rid = {107615: 107616}.get(rid, rid)
    return run_timing(load_experiment(operating_rid, figure_id="supplement.bell_state_budget_table"))
