"""Two-ion density-matrix model of white transverse magnetic-field noise during the logical entangling gate.

Two spin-5/2 ions (6 levels each, ascending m; 36-dimensional two-ion space, ion 1 major; row-major vectorised
density matrices, superoperators of dimension 1296). White transverse field noise is the Lindblad dissipator of
sqrt(kappa) Jx and sqrt(kappa) Jy, either collective (Jx (x) 1 + 1 (x) Jx and the same for Jy: one field common to
both ions) or independent per ion. The rate out of level m is kappa (35/4 - m^2), so the measured flip rate gamma
out of m = +1/2 fixes kappa = gamma / 8.5.

The sequence is a list of segments with durations:

* ``static``: noise only, exp(kappa t N);
* ``loop``: one spin-dependent force loop, geometric phase (pi/4) sign (m1 + m2)^2 with the per-ion tensor light
  shift chi m^2 (chi = ``ssb_replay.CHI`` = 8.84 rad per loop, a model input), plus kappa t N;
* ``echo``: the instantaneous RF pi pulse exp(-i pi Jx) on both ions;
* ``compensation``: the Jz^2 compensation pulse, tensor shift -2 chi m^2 per ion, plus kappa t N.

Without noise the sequence is the ideal gate G = D E D with D = exp(-i (pi/4) sign (m1 + m2)^2). The input is the
product code state exp(-i (pi/2) Jx)|m = -5/2> on both ions (the RF pi/2 encoding pulse) and the target is G times
the input. Errors of the output state against the target:

* raw: 1 - <t|rho|t>;
* ideal detection: weight inside the code space orthogonal to the logical target, divided by the weight inside the
  code space;
* ideal correction: 1 - fidelity after the spin-cat Jz/Jz^2 recovery of ``spin_cat_recovery`` on each ion.

The recovery and code of ``spin_cat_recovery`` are written in the descending-m basis for Jx-eigenstate codewords;
here the codewords are those rotated about z by pi/2, mapped with U = exp(-i (pi/2) Jz) R (R reverses the basis
order): code C -> U C, recovery Kraus operators K -> K U^dag.

Shares are first-order errors divided by 2 gamma T (T the total exposure), i.e. the derivative of each error with
respect to gamma at gamma = 0; the derivative of a loop or compensation propagator is its exact Frechet derivative
(the noise-free generators are diagonal).
"""
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from src.data.disk_cache import disk_cached
from src.simulation.ssb_programs import I6, JX, JY, JZ, MVAL, rf
from src.simulation.ssb_replay import CHI, SIGN, dissipator, ideal_gate
from src.simulation.spin_cat_code import spin_cat_recovery

FLIP_RATE_FACTOR = 35 / 4 - 0.25   # kappa (35/4 - m^2) at m = +1/2
BELL_LOOP_S = 47.43e-6             # Bell budget operating point: mean loop time of the raw and detected acquisitions
BELL_TIMELINE_RID = 107669         # Bell-state run whose pulse sequence sets the other segment durations


@lru_cache(maxsize=2)
def noise_generator(collective):
    """Unit-rate dissipator N (1296 x 1296) of transverse field noise, common field or independent per ion."""
    if collective:
        ops = [np.kron(J, I6) + np.kron(I6, J) for J in (JX, JY)]
    else:
        ops = [np.kron(J, I6) for J in (JX, JY)] + [np.kron(I6, J) for J in (JX, JY)]
    return sum(dissipator(L) for L in ops)


def _diagonal_hamiltonian(chi, loop):
    """Diagonal of the two-ion phase over one segment: chi (m1^2 + m2^2) [+ (pi/4) sign (m1 + m2)^2]."""
    m1, m2 = np.repeat(MVAL, 6), np.tile(MVAL, 6)
    h = chi * (m1 ** 2 + m2 ** 2)
    return h + (0.25 * np.pi * SIGN * (m1 + m2) ** 2 if loop else 0)


def _diagonal_generator(h):
    """Diagonal of -i[H, .] for diagonal H (row-major vec)."""
    return -1j * (np.repeat(h, 36) - np.tile(h, 36))


@lru_cache(maxsize=1)
def gate_operators():
    """Echo E, encoding pulse b0, ideal gate G (36 x 36) and the input state b0[:, 0]."""
    E = np.kron(rf(np.pi, 0.0), rf(np.pi, 0.0))
    b0 = np.kron(rf(np.pi / 2, 0.0), rf(np.pi / 2, 0.0))
    return E, b0, ideal_gate(E, SIGN), b0[:, 0]


@lru_cache(maxsize=1)
def code_and_recovery():
    """Code isometry (6 x 2) and recovery Kraus operators (2 x 6) of one ion in this model's basis."""
    code, kraus = spin_cat_recovery()
    U = expm(-0.5j * np.pi * JZ) @ np.eye(6)[::-1]
    return U @ code, tuple(K @ U.conj().T for K in kraus)


def _vec(rho):
    return rho.reshape(-1)


def _mat(v):
    return v.reshape(36, 36)


def _segment_parts(segment, collective):
    """(zeroth-order propagator as a function on vectors, derivative of the propagator per unit kappa)."""
    kind, t = segment[0], segment[1]
    N = noise_generator(collective)
    if kind == "static":
        return (lambda v: v), (lambda v: t * (N @ v))
    if kind == "echo":
        E = gate_operators()[0]
        return (lambda v: _vec(E @ _mat(v) @ E.conj().T)), (lambda v: 0 * v)
    a = _diagonal_generator(_diagonal_hamiltonian(segment[2], kind == "loop"))
    ea = np.exp(a)
    d = a[:, None] - a[None, :]
    divided = np.where(d == 0, 1.0, np.expm1(d) / np.where(d == 0, 1, d))
    frechet = ea[None, :] * divided * (t * N)        # exact derivative of exp(A + kappa t N) at kappa = 0
    return (lambda v: ea * v), (lambda v: frechet @ v)


def _first_order_state(segments, collective):
    """Target vector and d rho / d kappa (36 x 36) of the output state at kappa = 0."""
    *_, G, psi = gate_operators()
    parts = [_segment_parts(s, collective) for s in segments]
    before = [_vec(np.outer(psi, psi.conj()))]
    for zeroth, _ in parts:
        before.append(zeroth(before[-1]))
    target = G @ psi
    if np.abs(_mat(before[-1]) - np.outer(target, target.conj())).max() > 1e-10:
        raise RuntimeError("noise-free sequence is not the ideal gate")
    drho = np.zeros(1296, complex)
    for i, (_, derivative) in enumerate(parts):
        v = derivative(before[i])
        for zeroth, _ in parts[i + 1:]:
            v = zeroth(v)
        drho += v
    return target, _mat(drho)


def _error_terms(target, rho):
    """(target overlap, code-space weight, recovered fidelity) as linear functionals of rho."""
    code, kraus = code_and_recovery()
    C2 = np.kron(code, code)
    logical = C2.conj().T @ target
    projector = C2 @ C2.conj().T
    overlap = float(np.real(target.conj() @ rho @ target))
    weight = float(np.real(np.trace(projector @ rho)))
    recovered = sum(np.kron(K1, K2) @ rho @ np.kron(K1, K2).conj().T for K1 in kraus for K2 in kraus)
    return overlap, weight, float(np.real(logical.conj() @ recovered @ logical))


def sequence_errors(segments, collective):
    """Raw, ideal-correction and ideal-detection first-order errors of the output state per unit gamma (per 1/s)."""
    target, drho = _first_order_state(segments, collective)
    overlap, weight, recovered = (x / FLIP_RATE_FACTOR for x in _error_terms(target, drho))
    return dict(raw=-overlap, error_corrected=-recovered, error_detected=weight - overlap)


def exposure_s(segments):
    return sum(s[1] for s in segments if s[0] != "echo")


def error_shares(segments, collective):
    """First-order errors as shares of 2 gamma T."""
    T = exposure_s(segments)
    return {k: v / (2 * T) for k, v in sequence_errors(segments, collective).items()}


@lru_cache(maxsize=1)
def bell_timing():
    """Segment durations (s) of the Bell sequence between the end of encoding and the start of decoding, from the
    pulse timeline of RID 107669 with the loop time set to ``BELL_LOOP_S``."""
    from src.analysis.gate_sequence.pulse_timeline import build_timeline, load_gate_params
    from src.data.loader import load_experiment
    run = load_experiment(BELL_TIMELINE_RID, figure_id="supplement.bell_state_budget_table")
    p = replace(load_gate_params(run), pulse_time=BELL_LOOP_S)
    pulses = build_timeline(p).pulses
    shaped = [q for q in pulses if q.label in ("gate half 1", "gate half 2")]
    square = [q for q in pulses if q.section == "Logical entangling gate" and q.lane == "Raman 1"]
    encode = next(q for q in pulses if q.section == "Encode")
    decode = next(q for q in pulses if q.section == "Decode")
    correction = next(q for q in pulses if q.label == "Jz² corr.")
    timing = dict(storage=decode.start - encode.end, loop=p.pulse_time,
                  echo_gap=shaped[1].start - shaped[0].start - p.pulse_time,
                  delay=correction.start - square[1].end, compensation=correction.duration)
    timing["idle"] = (timing["storage"] - 2 * timing["loop"] - timing["echo_gap"] - timing["delay"]
                      - timing["compensation"]) / 2
    return timing


def bell_segments(timing=None):
    """Idle, loop, echo gap (half before and half after the echo), loop, delay, compensation, idle."""
    t = timing or bell_timing()
    return (("static", t["idle"]), ("loop", t["loop"], CHI), ("static", t["echo_gap"] / 2), ("echo", 0.0),
            ("static", t["echo_gap"] / 2), ("loop", t["loop"], CHI), ("static", t["delay"]),
            ("compensation", t["compensation"], -2 * CHI), ("static", t["idle"]))


@disk_cached()
def bell_error_shares():
    """{"common"|"independent": {raw, error_corrected, error_detected}} first-order shares of 2 gamma T over the
    Bell sequence."""
    segments = bell_segments()
    return {name: error_shares(segments, collective)
            for name, collective in (("common", True), ("independent", False))}
