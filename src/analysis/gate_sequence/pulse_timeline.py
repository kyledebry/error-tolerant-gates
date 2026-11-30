"""Single-trial timeline of the logical entangling gate (RIDs 107669 and 112971).

Mirrors ``LogicalQubitGate.run_once`` (ARTIQ repository, NDScan/logical_qubit_gate.py
and the fragments it calls) for an accepted, non-erased trial,
from the end of sideband cooling (t = 0, end of the last 854 quench pulse) to the
start of Doppler recooling. Besides explicit ``delay`` calls, the timeline includes
the time ARTIQ 9 drivers spend writing to hardware: Urukul AD9910 profile and
attenuator SPI transfers, SU-Servo memory writes and Phaser IIR enables. The
sub-8 ns ``at_mu`` alignment and EEPROM IO_UPDATE delay of ``AD9910.set`` are ignored.

Two code versions are modelled:
  * 2026-10-07 (RID 107669, ``load_gate_params``): Urukul RF, 5-pulse composite state prep,
    3 deshelve pulses per erasure level, J_z^2 correction angle 2π·jz2_corr_angle. The calibration
    values the run used are not in its own archive (``reference_datasets``): the J_z^2 look-up tables
    are those written by the calibration runs RID 107659 (``Jz2PulseTrainCalibration``) and RID 107658
    (``Jz2AmplitudeRampCalibration``) just before it, the pi times and Raman amplitude those archived
    by RID 107671 (``SimpleTickleScan``, taken right after it), and the two detection durations are
    the measured inputs in ``data/inputs/detection_times_107669.json``.
  * 2026-10-21 (RID 112971, ``LogicalGateQEC`` at its defaults, ``load_gate_params_archive``):
    RF on a Phaser tone (``ZeemanRF``: writes >= 104 ns apart, no attenuator), the
    ``rf_reset`` phase reset before encoding, an 11-pulse composite π (``ErasureSPAM.cp11``),
    2 deshelve pulses for the m = ±1/2, ±3/2 erasure levels with the m = -1/2 and +1/2 pulses
    at amplitude 0.25 for 2.48 and 2.37 π times, and a J_z^2 correction angle
    (2π·jz2_corr_angle − gate J_z^2) mod 2π that is always applied.
Phaser oscillator register writes are taken to take no timeline time beyond the 104 ns spacing.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from typing import Optional

import numpy as np

NS = 1e-9
US = 1e-6
_COARSE = 8 * NS  # RTIO coarse period


def _spi_transfer(bits, div):
    """``SPIMaster.write`` duration: ((length + 1) * div + 1) coarse cycles."""
    return ((bits + 1) * div + 1) * _COARSE


# AD9910.set_mu: three SPI config writes, 8/32/32-bit transfers at div 2, IO_UPDATE.
DDS_SET = 3 * _COARSE + _spi_transfer(8, 2) + 2 * _spi_transfer(32, 2) + 8 * NS
# urukul.CPLD.set_all_att_mu: one config write and a 32-bit transfer at div 6.
ATT_SET = _COARSE + _spi_transfer(32, 6)
SUSERVO_SET_DDS = 4 * _COARSE
PHASER_IIR_WRITE = _COARSE
DELAY_MU_256 = 256 * NS
DETECT_TAIL = 150 * US  # Doppler.detectAndCount keeps 397/866 on after the PMT gate
DMA_STEP = 100 * NS  # SmoothPulse.prep_dma_sequence update_timestep
SERVO_DELAY = 4 * US  # MTDDSPhaserFragment.play_sequence_mu default
NUM_ROBUST_READOUT = 3  # ErasureSPAM.num_robust_readout_pulses default
RAMAN_FRAC_PI = 1.0  # SpinCatHadamard.raman_frac_pi default
PHASER_GAP = 104 * NS  # ZeemanRF.PHASER_GAP_MU: minimum spacing of writes to one Phaser tone
PHASER_RF_SET = 2 * PHASER_GAP  # ftw, pow, then the asf write that starts the pulse
PHASER_FRAME_RESET = 3 * PHASER_GAP  # ZeemanRF.reset_phase: ftw, clear, space, run, gap
GATE_RELIABLE_MIN_TIME = 30 * US  # LogicalQubitGate: shorter gates are stretched at lower power
# ErasureSPAM (2026-10-21): weak deshelving of the m = -1/2 (OP) and +1/2 (m12_p12) lines
ERASURE_TIME_SCALE = {"OP": 2.48, "m12_p12": 2.37}
ERASURE_PULSES_MIDDLE = 2

# ErasureSPAM.detect_erasures deshelves m_J = -3/2, -1/2, +1/2, +3/2 (qubit_state 0).
ERASURE_LINES = [("−3/2", "m12_m32"), ("−1/2", "OP"), ("+1/2", "m12_p12"), ("+3/2", "HighOP")]


def _ns(t):
    return round(t / NS) * NS


@dataclass(frozen=True)
class GateParams:
    pulse_time: float
    ramp_frac: float
    jz2_corr_angle: float
    carrier_pi: float
    rf_pi: float
    erasure_pis: tuple
    detect: float
    detect_2br: float
    jz2_theta_single: np.ndarray
    jz2_time: np.ndarray
    amp_lut: np.ndarray
    amp_lut_fraction: np.ndarray
    raman0_amplitude: float
    # 2026-10-07 defaults; load_gate_params_archive sets the 2026-10-21 values.
    rf_set: float = ATT_SET + DDS_SET
    frame_reset: float = 0.0
    prep_pulses: int = 5
    erasure_pulses: int = NUM_ROBUST_READOUT
    jz2_corr_theta: Optional[float] = None  # None: 2π·jz2_corr_angle if > 0, else no pulse


DETECTION_TIMES_FILE = "data/inputs/detection_times_107669.json"
# Calibration values of RID 107669: (source RID, HDF5 group, dataset keys)
REFERENCE_DATASET_SOURCES = (
    (107659, "datasets", ("lines.raman0.interpolations.jz2.n_pulses", "lines.raman0.interpolations.jz2.theta",
                          "lines.raman0.interpolations.jz2.time")),
    (107658, "datasets", ("lines.raman0.interpolations.jz2_amp.amp",
                          "lines.raman0.interpolations.jz2_amp.rabi_fraction")),
    (107671, "archive", ("lines.Carrier.pi_time", *(f"lines.{line}.pi_time" for _, line in ERASURE_LINES),
                         "lines.Zeeman_D52.pi_time", "lines.raman0.amplitude")),
)


def reference_datasets() -> dict:
    """Calibration values used by the Bell-state reference run RID 107669 (2026-10-07), by dataset key: the
    values of ``REFERENCE_DATASET_SOURCES`` read from those runs, and ``time.detect`` / ``time.detect_2br`` from
    ``DETECTION_TIMES_FILE``. Scalars are returned as floats, look-up tables as arrays."""
    import h5py

    from config import DATA_DIR
    from src.data.loader import fetch_experiment

    out = {}
    for rid, group, keys in REFERENCE_DATASET_SOURCES:
        with h5py.File(fetch_experiment(rid), "r") as h5:
            for key in keys:
                value = np.asarray(h5[group][key][()])
                out[key] = float(value) if value.ndim == 0 else value.astype(float)
    detection = json.loads((DATA_DIR.parent / DETECTION_TIMES_FILE).read_text())["values_s"]
    out.update({key: float(value) for key, value in detection.items()})
    return out


def load_gate_params(run, datasets=None):
    """Combine ndscan overrides from ``run`` with the calibration values ``datasets`` (dataset key -> value;
    default ``reference_datasets()``, those of RID 107669)."""
    ds = reference_datasets() if datasets is None else datasets
    prefix = "logical_qubit_gate.LogicalQubitGate."
    return GateParams(
        pulse_time=float(run.params[prefix + "pulse_time"]),
        ramp_frac=float(run.params[prefix + "ramp_frac"]),
        jz2_corr_angle=float(run.params[prefix + "jz2_corr_angle"]),
        carrier_pi=ds["lines.Carrier.pi_time"],
        rf_pi=ds["lines.Zeeman_D52.pi_time"],
        erasure_pis=tuple((m, ds[f"lines.{line}.pi_time"]) for m, line in ERASURE_LINES),
        detect=ds["time.detect"],
        detect_2br=ds["time.detect_2br"],
        jz2_theta_single=np.asarray(ds["lines.raman0.interpolations.jz2.theta"])
        / int(ds["lines.raman0.interpolations.jz2.n_pulses"]),
        jz2_time=np.asarray(ds["lines.raman0.interpolations.jz2.time"]),
        amp_lut=np.asarray(ds["lines.raman0.interpolations.jz2_amp.amp"]),
        amp_lut_fraction=np.asarray(ds["lines.raman0.interpolations.jz2_amp.rabi_fraction"]),
        raman0_amplitude=float(ds["lines.raman0.amplitude"]),
    )


def _gate_jz2(pulse_time, ramp_frac, raman0_pi, raman1_pi):
    """J_z^2 rotation of the two gate playbacks (``LogicalQubitGate.run_once``, 2026-10-21)."""
    power = 1.0
    if 0.0 < pulse_time < GATE_RELIABLE_MIN_TIME:
        power, pulse_time = pulse_time / GATE_RELIABLE_MIN_TIME, GATE_RELIABLE_MIN_TIME
    t_ramp = ramp_frac * pulse_time
    return 2 * np.pi * ((pulse_time - t_ramp) * power / raman0_pi + pulse_time / raman1_pi)


class ArchiveValues:
    """Values in a run's HDF5 ``/archive`` group, each read when it is accessed."""

    def __init__(self, h5_path):
        self.h5_path = h5_path

    def __getitem__(self, key):
        import h5py

        with h5py.File(self.h5_path, "r") as f:
            return f["archive"][key][()]


def load_gate_params_archive(h5_path, prefix="logical_gate_qec.LogicalGateQEC."):
    """Gate parameters of a 2026-10-21 ``LogicalGateQEC`` run from its HDF5 archive.

    ndscan overrides come from the expid; a scanned ``pulse_time`` must have a single value.
    """
    import h5py

    with h5py.File(h5_path, "r") as f:
        ds = ArchiveValues(h5_path)
        ndscan = json.loads(json.loads(f["expid"][()])["arguments"]["ndscan_params"])
        over = {k: v[0]["value"] for k, v in ndscan["overrides"].items()}
        pulse_time = over.get(prefix + "pulse_time")
        if pulse_time is None:
            fqns = [ax["fqn"] for ax in ndscan["scan"]["axes"]]
            key = f"ndscan.rid_{int(f['rid'][()])}.points.axis_{fqns.index(prefix + 'pulse_time')}"
            values = np.unique(np.asarray(f["datasets"][key]))
            if len(values) != 1:
                raise ValueError(f"pulse_time is scanned over {len(values)} values")
            pulse_time = float(values[0])
    if not int(ds["rf.use_phaser"]):
        raise ValueError("load_gate_params_archive models the Phaser RF path only")
    ramp_frac = float(over[prefix + "ramp_frac"])
    angle = float(over[prefix + "jz2_corr_angle"])
    theta = 2 * np.pi * angle - _gate_jz2(pulse_time, ramp_frac, float(ds["lines.raman0.pi_time"]),
                                          float(ds["lines.raman1.pi_time"]))
    return GateParams(
        pulse_time=float(pulse_time),
        ramp_frac=ramp_frac,
        jz2_corr_angle=angle,
        carrier_pi=float(ds["lines.Carrier.pi_time"]),
        rf_pi=float(ds["lines.Zeeman_D52.pi_time"]),
        erasure_pis=tuple((m, float(ds[f"lines.{line}.pi_time"]) * ERASURE_TIME_SCALE.get(line, 1.0))
                          for m, line in ERASURE_LINES),
        detect=float(ds["time.detect"]),
        detect_2br=float(ds["time.detect_2br"]),
        jz2_theta_single=np.asarray(ds["lines.raman0.interpolations.jz2.theta"])
        / int(ds["lines.raman0.interpolations.jz2.n_pulses"]),
        jz2_time=np.asarray(ds["lines.raman0.interpolations.jz2.time"]),
        amp_lut=np.asarray(ds["lines.raman0.interpolations.jz2_amp.amp"]),
        amp_lut_fraction=np.asarray(ds["lines.raman0.interpolations.jz2_amp.rabi_fraction"]),
        raman0_amplitude=float(ds["lines.raman0.amplitude"]),
        rf_set=PHASER_RF_SET,
        frame_reset=PHASER_FRAME_RESET,
        prep_pulses=11,
        erasure_pulses=ERASURE_PULSES_MIDDLE,
        jz2_corr_theta=float(np.mod(theta, 2 * np.pi)),
    )


def jz2_pulse_time(theta, theta_lut, time_lut):
    """``Jz2CalibratedPulseFragment._interp_time_from_theta_saved`` (linear extrapolation)."""
    if theta <= theta_lut[0]:
        return float(time_lut[0])
    if theta <= theta_lut[-1]:
        return float(np.interp(theta, theta_lut, time_lut))
    slope = (time_lut[-1] - time_lut[-2]) / (theta_lut[-1] - theta_lut[-2])
    return float(time_lut[-1] + slope * (theta - theta_lut[-1]))


def _command_amplitude(fraction, amp, rabi_fraction):
    """``MTDDSPhaserFragment._fractional_rabi_to_command_amplitude``."""
    order = np.argsort(amp)
    amp_sorted = np.clip(amp[order], 0.0, 1.0)
    frac_sorted = np.maximum.accumulate(np.clip(rabi_fraction[order], 0.0, 1.0))
    inv = np.argsort(frac_sorted)
    unique_frac, idx = np.unique(frac_sorted[inv], return_index=True)
    unique_amp = amp_sorted[inv][idx]
    if unique_frac[0] > 0.0:
        unique_frac, unique_amp = np.r_[0.0, unique_frac], np.r_[0.0, unique_amp]
    if unique_frac[-1] < 1.0:
        unique_frac, unique_amp = np.r_[unique_frac, 1.0], np.r_[unique_amp, unique_amp[-1]]
    return np.clip(np.interp(np.clip(fraction, 0.0, 1.0), unique_frac, unique_amp), 0.0, 1.0)


def smooth_gate_fraction(pulse_time, ramp_frac):
    """Programmed Rabi-fraction samples of ``SmoothPulse``: (sample times, fraction)."""
    times = np.arange(0, pulse_time + DMA_STEP, DMA_STEP)
    t_ramp = pulse_time * ramp_frac - 200 * NS
    t_hold = pulse_time * (1 - 2 * ramp_frac) + 400 * NS
    k = 2 * np.pi / (4 * t_ramp)
    fraction = np.where(
        times <= t_ramp, np.sin(k * times) ** 2,
        np.where(times <= t_ramp + t_hold, 1.0, np.cos(k * (times - t_ramp - t_hold)) ** 2))
    fraction[-1] = 0.0
    return times, fraction


def smooth_gate_dma(p: GateParams):
    """Replay the recorded smooth-gate DMA: (sample start times, Rabi fraction, duration)."""
    _, fraction = smooth_gate_fraction(p.pulse_time, p.ramp_frac)
    asf = np.round(_command_amplitude(fraction, p.amp_lut, p.amp_lut_fraction) * 32767)
    starts, t = dma_sample_starts(asf, round(p.raman0_amplitude * 32767))
    return starts, fraction, t


def dma_sample_starts(asf, max_asf):
    """Sample start times and total duration, including the servo-toggle writes of ``play_sequence_mu``."""
    needed = int(round(SERVO_DELAY / NS) / round(DMA_STEP / NS))
    starts, t, servo_on, elapsed = [], 0.0, False, 0
    for a in asf:
        starts.append(t)
        t += DMA_STEP
        if a == max_asf and not servo_on:
            elapsed += 1
            if elapsed >= needed:
                t += PHASER_IIR_WRITE
                servo_on = True
        elif a < max_asf and servo_on:
            t += PHASER_IIR_WRITE
            servo_on = False
    return np.array(starts), t


@dataclass(frozen=True)
class Pulse:
    lane: str
    start: float
    duration: float
    label: str = ""
    section: str = ""
    group: Optional[str] = None
    shape: Optional[tuple] = None  # (relative sample starts, Rabi fraction)

    @property
    def end(self):
        return self.start + self.duration


@dataclass
class Timeline:
    t: float = 0.0
    pulses: list = field(default_factory=list)
    optional: set = field(default_factory=set)
    _section: str = ""
    _group: Optional[str] = None

    def delay(self, dt):
        self.t += _ns(dt)

    def pulse(self, lane, duration, label="", advance=True, shape=None):
        pulse = Pulse(lane, self.t, _ns(duration), label, self._section, self._group, shape)
        self.pulses.append(pulse)
        if advance:
            self.t += pulse.duration
        return pulse

    @contextmanager
    def section(self, name, optional=False):
        self._section = name
        if optional:
            self.optional.add(name)
        yield
        self._section = ""

    @contextmanager
    def group(self, name):
        self._group = name
        yield
        self._group = None

    def extent(self, *, section=None, group=None):
        members = [p for p in self.pulses
                   if (section is None or p.section == section) and (group is None or p.group == group)]
        return min(p.start for p in members), max(p.end for p in members)

    @property
    def sections(self):
        return list(dict.fromkeys(p.section for p in self.pulses))

    @property
    def groups(self):
        return list(dict.fromkeys(p.group for p in self.pulses if p.group))


def _rf_rotation(tl, p, angle_over_pi, label):
    tl.delay(p.rf_set)
    tl.pulse("RF", p.rf_pi * angle_over_pi, label)


def _jz2(tl, p, theta, label):
    """``Jz2CalibratedPulseFragment.jz2`` without spin echo; phaser amplitude drops after the IIR write."""
    duration = jz2_pulse_time(theta, p.jz2_theta_single, p.jz2_time)
    if duration <= 0.1 * US:
        tl.delay(duration)
        return
    tl.pulse("Raman 0", _ns(duration) + PHASER_IIR_WRITE, label)


def _gate_half(tl, envelope, label):
    """``playback_dma_w_spin_echo`` half: SU-Servo beam brackets the phaser DMA by 2 µs."""
    starts, fraction, duration = envelope
    start = tl.t
    tl.delay(2 * US)
    tl.pulse("Raman 0", duration, label, shape=(starts, fraction))
    tl.delay(2 * US)
    tl.pulses.append(Pulse("Raman 1", start, tl.t - start, "", tl._section, tl._group))


def _robust_deshelve(tl, pi_time, name, pulses=NUM_ROBUST_READOUT):
    tl.delay(10 * US)
    with tl.group(name):
        for _ in range(pulses):
            tl.delay(ATT_SET + DELAY_MU_256 + DDS_SET + DELAY_MU_256)
            tl.pulse("397", 10 * US)
            tl.delay(5 * US)
            tl.delay(ATT_SET + DELAY_MU_256 + DDS_SET + DELAY_MU_256)
            tl.pulse("729", pi_time)
            tl.delay(5 * US)


def _detect(tl, detect_time):
    tl.delay(2 * (ATT_SET + DDS_SET))
    for lane in ("397", "866"):
        tl.pulse(lane, detect_time + DETECT_TAIL, advance=False)
    tl.pulse("PMT", detect_time, "PMT")
    tl.delay(DETECT_TAIL)


def build_timeline(p: GateParams, *, analysis=True, erasure=True):
    """Return the trial timeline; ``analysis``/``erasure`` toggle the optional blocks."""
    tl = Timeline()
    envelope = smooth_gate_dma(p)
    tl.delay(DELAY_MU_256)  # trailing delay of the last optical-pumping quench

    with tl.section("729 state prep"), tl.group("cp_robust"):
        tl.delay(ATT_SET)
        for _ in range(p.prep_pulses):
            tl.delay(DDS_SET)
            tl.pulse("729", p.carrier_pi)
    tl.delay(4 * US + 1 * US + 5 * US)  # delay, scope trigger pulse, delay
    tl.delay(p.frame_reset)  # LogicalGateQEC._frame_start (rf_reset)

    with tl.section("Encode"):
        _rf_rotation(tl, p, 0.5, "π/2")
    tl.delay(5 * US)

    with tl.section("Logical entangling gate"):
        tl.delay(SUSERVO_SET_DDS + 10 * US)
        _gate_half(tl, envelope, "gate half 1")
        tl.delay(10 * US)
        _rf_rotation(tl, p, 1.0, "π")
        tl.delay(2 * US + 3 * US + 5 * US)
        _gate_half(tl, envelope, "gate half 2")
        tl.delay(5 * US)
        theta = p.jz2_corr_theta
        if theta is None and p.jz2_corr_angle > 0.0:
            theta = 2 * np.pi * p.jz2_corr_angle
        if theta is not None:
            _jz2(tl, p, theta, "Jz² corr.")
            tl.delay(5 * US)

    with tl.section("Decode"):
        _rf_rotation(tl, p, 0.5, "π/2")
    tl.delay(5 * US)

    if analysis:
        with tl.section("Parity analysis", optional=True):
            _rf_rotation(tl, p, 0.5, "π/2")
            tl.delay(2 * US)
            _jz2(tl, p, np.pi * RAMAN_FRAC_PI, "Jz²(π)")
            tl.delay(2 * US)
            _rf_rotation(tl, p, 0.5, "π/2")

    if erasure:
        with tl.section("Erasure conversion", optional=True):
            for m, pi_time in p.erasure_pis:
                _robust_deshelve(tl, pi_time, f"erasure {m}", p.erasure_pulses)
            _detect(tl, p.detect)

    with tl.section("Readout"):
        _robust_deshelve(tl, p.carrier_pi, "readout −5/2")
        _detect(tl, p.detect_2br)
    tl.delay(20 * US)  # then Doppler recooling
    return tl
