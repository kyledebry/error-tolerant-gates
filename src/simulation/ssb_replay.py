"""Replay of SSB programs through error channels: two spin-5/2 ions, 36 levels, density matrices or state vectors.

Every operation of a program (``ssb_programs``) is played as an operator on the two ions:

* RF pulses: finite pulses with an in-pulse detuning d (per ion, Hz) and a fractional over-rotation e,
  exp(-i (theta (1 + e)(cos 2 pi phi Jx + sin 2 pi phi Jy) + 2 pi d tau Jz)), with the pulse duration tau of
  ``rf_pulse_duration``; Clifford Jz^2 pulses and frame updates are ideal;
* erasure checks: the six (or, for deferred checks, four) RF pulses of the check, the first two followed by the
  deshelving projection that removes the levels m = -3/2, -1/2 (a removed trial is flagged: its weight leaves the
  accepted trace);
* the entangling gate: the ideal G = D E D with D = exp(-i (pi/4) s (m1 + m2)^2) and the RF echo E, or a gate
  superoperator with an error channel (``scattering_gate_superop``, ``spin_flip_gate_superop``);
* readout: the closing RF pi/2 pulse at phase 1/2, an RF pi on the flipped trials, and per-ion assignment errors.

The error per inserted gate is the slope of the wrong fraction among accepted trials against the number of filled
slots (``error_per_gate``). The error of one gate alone is the wrong fraction after one gate and one ideal check
(``gate_error_after_check``). Superoperators act on row-major vectorised density matrices (dimension 1296).
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from src.simulation import ssb_programs as S
from src.simulation.ssb_programs import I6, JX, JY, JZ, MVAL, NVAL

PI_TIME_S = 54.99e-6       # RF pi time of the replays
SIGN = -1                  # sign of the gate's geometric phase
# Per-ion tensor light-shift phase of one force loop (rad, coefficient of m^2). A model input, not derived from the
# run files: a phase of many radians, so that a scattering return in mid-loop is dephased; the compensation pulse
# undoes the tensor phase of both loops (-2 CHI).
CHI = 8.84
COMP_FRACTION = 0.05       # light exposure of the Jz^2 compensation pulse, in units of one loop
CODE_WEIGHTS = np.array([1, 5, 10, 10, 5, 1]) / 32.0   # weight of each m in the code states


def rf_pulse_duration(angle, pi_time=PI_TIME_S):
    """Duration (s) of an RF pulse of ``angle``: the area time plus 5 us of edges; short pulses are stretched."""
    d = abs(angle) / np.pi * pi_time
    return d + 5e-6 if d >= 5e-6 else 10e-6 + 0.19 * d


def finite_rf(pi_time, detuning_hz, over_rotation):
    """One-ion RF pulse model rf(angle, phase) with in-pulse detuning and over-rotation (memoised)."""
    cache = {}

    def pulse(angle, phase):
        key = (round(angle, 12), round(phase, 12))
        if key not in cache:
            tau = rf_pulse_duration(angle, pi_time)
            cache[key] = expm(-1j * (angle * (1 + over_rotation) * (np.cos(2 * np.pi * phase) * JX
                                                                    + np.sin(2 * np.pi * phase) * JY)
                                     + 2 * np.pi * detuning_hz * tau * JZ))
        return cache[key]
    return pulse


def check_operator(rf, variant, pulses=6, deshelve_amplitude=(0.0, 0.0), wait_729=0.0, detuning_hz=0.0):
    """Kraus operator (6 x 6) of one accepted erasure check on one ion.

    ``pulses``: 6 (full check) or 4 (deferred check, without the final pi pair). ``deshelve_amplitude``: amplitude left
    in m = -3/2, -1/2 by each deshelving projection (0: ideal). ``wait_729``: free precession at the detuning during
    each of the two shelving stages."""
    p = np.eye(6, dtype=complex)
    p[1, 1], p[2, 2] = deshelve_amplitude
    fz = expm(-2j * np.pi * detuning_hz * wait_729 * JZ)
    k = np.eye(6, dtype=complex)
    for j, (angle, phase) in enumerate(S.check_pulses(variant)[:pulses]):
        k = rf(angle, phase) @ k
        if j in S.CHECK_DESHELVE_AFTER:
            k = fz @ p @ k
    return k


def gate_phase(sign=SIGN):
    """Diagonal of D = exp(-i (pi/4) sign (m1 + m2)^2)."""
    return np.exp(-0.25j * np.pi * sign * NVAL ** 2)


def ideal_gate(E, sign=SIGN):
    """G = D E D for the echo E (36 x 36)."""
    d = gate_phase(sign)
    return (d[:, None] * E) * d[None, :]


def build_ops(d_a=0.0, d_b=0.0, over=0.0, pi_time=PI_TIME_S, wait_729=0.0, check_pulses=6,
              deshelve_amplitude=(0.0, 0.0), sign=SIGN):
    """Two-ion operators of a program with RF detunings ``d_a``, ``d_b`` (Hz, ions 1 and 2) and over-rotation ``over``.

    Keys: E (echo), G (gate with that echo), checks {variant: Kraus}, cl (24 Cliffords), b0 (opening pi/2),
    b1 (closing pi/2 at phase 1/2), fu (readout flip pi)."""
    rfa, rfb = finite_rf(pi_time, d_a, over), finite_rf(pi_time, d_b, over)
    checks = {v: np.kron(check_operator(rfa, v, check_pulses, deshelve_amplitude, wait_729, d_a),
                         check_operator(rfb, v, check_pulses, deshelve_amplitude, wait_729, d_b)) for v in range(4)}

    def clifford(rf, ops):
        u = np.eye(6, dtype=complex)
        for op, angle, phase in ops:
            if op == S.OP_RF:
                w = rf(angle, phase)
            elif op == S.OP_JZ2:
                w = expm(-1j * angle * (-JZ @ JZ / 2))
            else:
                w = expm(-1j * angle * JZ)
            u = w @ u
        return u
    cl = [np.kron(clifford(rfa, o), clifford(rfb, o)) for o in S.library()[0]]

    def both(angle, phase):
        return np.kron(rfa(angle, phase), rfb(angle, phase))
    E = both(np.pi, 0.0)
    return dict(E=E, G=ideal_gate(E, sign), checks=checks, cl=cl, b0=both(np.pi / 2, 0.0), b1=both(np.pi / 2, 0.5),
                fu=both(np.pi, 0.0))


# ------------------------------------------------------------------ gate channels
def dissipator(L):
    """Lindblad dissipator of jump operator L (row-major vectorisation)."""
    LL = L.conj().T @ L
    i = np.eye(L.shape[0])
    return np.kron(L, L.conj()) - 0.5 * np.kron(LL, i) - 0.5 * np.kron(i, LL.T)


def reorder(s2):
    """Superoperator index order (a, a', b, b') -> two-ion row-major (a b, a' b')."""
    return s2.reshape(6, 6, 6, 6, 6, 6, 6, 6).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(1296, 1296)


@lru_cache(maxsize=1)
def jump_matrices():
    """M[b][(q, d)] (6 x 6, ascending m): Raman scattering amplitude |m + d><m| for beam b and emitted polarisation q,
    a coherent sum over the initial m (``d52_returns.scattering_operators``, P3/2 eliminated)."""
    from src.analysis.error_channels.d52_returns import scattering_operators
    C = scattering_operators()               # C[source, beam, q, d], descending m, destination = source - delta
    out = []
    for b in range(2):
        ms = []
        for qi in range(3):
            for di, delta in enumerate(range(-2, 3)):
                M = np.zeros((6, 6), complex)
                for s in range(6):
                    dest = s - delta
                    if 0 <= dest < 6 and C[s, b, qi, di] != 0:
                        M[5 - dest, 5 - s] = C[s, b, qi, di]
                if np.any(M):
                    ms.append(M)
        out.append(tuple(ms))
    return tuple(out)


def single_ion_generator(u2, branching, chi):
    """Generator (36 x 36) of one ion per unit time: tensor shift chi m^2, scattering sum_b u2[b] B_b^dag B_b, of which
    a fraction ``branching`` returns to D5/2 through the jump matrices; returns (generator, total rate by m)."""
    Ms = jump_matrices()
    gam = sum(u2[b] * sum(M.conj().T @ M for M in Ms[b]) for b in range(2))
    H = np.diag(chi * MVAL ** 2).astype(complex) - 0.5j * gam
    g = -1j * (np.kron(H, I6) - np.kron(I6, H.conj()))
    for b in range(2):
        for M in Ms[b]:
            g += branching * u2[b] * np.kron(M, M.conj())
    return g, np.real(np.diag(gam))


def _loop_phase_generator(sign):
    nn = np.add.outer(MVAL, MVAL).ravel() ** 2
    h = 0.25 * np.pi * sign * nn
    return -1j * (np.diag(np.repeat(h, 36)) - np.diag(np.tile(h, 36)))


def scattering_gate_superop(loss_two_ions, branching, E, sign=SIGN, chi=CHI, beam_weights=(1.0, 1.0),
                            comp_fraction=COMP_FRACTION, scatter=True):
    """Gate superoperator (loop, echo E, loop, compensation) with Raman scattering during the light.

    Each loop is the Lindblad evolution under the (m1 + m2)^2 interaction, the tensor light shift and the scattering;
    the compensation undoes the tensor phase of both loops with ``comp_fraction`` of a loop's exposure.
    ``loss_two_ions``: flagged probability per gate (both ions, averaged over the code weights of m), which sets the
    scattering scale; a fraction ``branching`` of the scattering returns to D5/2. Returns (superoperator, info)."""
    bw = np.array(beam_weights, float) / np.sum(beam_weights)
    _, g0 = single_ion_generator(bw, branching, 0.0)
    per_loop = loss_two_ions / 2 / (1 - branching) / (CODE_WEIGHTS @ g0) / (2 + comp_fraction) if scatter else 0.0
    u2 = bw * per_loop
    g1, gam = single_ion_generator(u2, branching, chi)
    gen = reorder(np.kron(g1, np.eye(36)) + np.kron(np.eye(36), g1)) + _loop_phase_generator(sign)
    s_loop = expm(gen)
    gc, _ = single_ion_generator(u2 * comp_fraction, branching, -2 * chi)
    s_comp = expm(reorder(np.kron(gc, np.eye(36)) + np.kron(np.eye(36), gc)))
    info = dict(loss_by_m=((1 - branching) * gam * (2 + comp_fraction)).tolist(),
                return_by_m=(branching * gam * (2 + comp_fraction)).tolist())
    return s_comp @ s_loop @ np.kron(E, E.conj()) @ s_loop, info


def spin_flip_gate_superop(E, p_flip, collective, sign=SIGN, chi=CHI, comp_fraction=COMP_FRACTION):
    """Gate superoperator with white transverse field noise during the light: jump operators sqrt(kappa) Jx and
    sqrt(kappa) Jy on both ions together (one field, ``collective``) or on each ion. ``p_flip`` = gamma T, the flip
    probability out of m = +1/2 over the gate's light exposure; the rate out of m is kappa (35/4 - m^2), so
    kappa T = p_flip / 8.5, shared between the two loops and the compensation."""
    k_loop = p_flip / 8.5 / (2 + comp_fraction)
    if collective:
        Ls = [np.kron(J, I6) + np.kron(I6, J) for J in (JX, JY)]
    else:
        Ls = [np.kron(J, I6) for J in (JX, JY)] + [np.kron(I6, J) for J in (JX, JY)]
    noise = sum(dissipator(L) for L in Ls)

    def shift(chi_):
        g1, _ = single_ion_generator(np.zeros(2), 0.0, chi_)
        return reorder(np.kron(g1, np.eye(36)) + np.kron(np.eye(36), g1))
    s_loop = expm(shift(chi) + _loop_phase_generator(sign) + k_loop * noise)
    s_comp = expm(shift(-2 * chi) + comp_fraction * k_loop * noise)
    return s_comp @ s_loop @ np.kron(E, E.conj()) @ s_loop


def unitary_superop(U):
    return np.kron(U, U.conj())


# ------------------------------------------------------------------ program replay
def _batches(rows, i):
    out = {}
    for j, r in enumerate(rows):
        if i < len(r["events"]):
            out.setdefault(tuple(r["events"][i]), []).append(j)
    return {k: np.array(v) for k, v in out.items()}


def replay_density(rows, ops, full_gate=None, sup_gate=None):
    """Density-matrix replay of program rows. Every gate (boundary or filled slot) is ``full_gate`` (a superoperator)
    if given, else G followed by ``sup_gate`` (if given). Returns (readout flips, populations of the levels
    (-5/2, -5/2), (-5/2, +5/2), (+5/2, -5/2), (+5/2, +5/2) after readout, Clifford count per row)."""
    psi = ops["b0"][:, 0]
    R = np.tile(np.outer(psi, psi.conj())[None], (len(rows), 1, 1))

    def uni(u, idx):
        R[idx] = np.einsum("ab,rbc,dc->rad", u, R[idx], u.conj(), optimize=True)

    def sup(s, idx):
        R[idx] = (R[idx].reshape(len(idx), 1296) @ s.T).reshape(len(idx), 36, 36)
    ncl = np.zeros(len(rows))
    for i in range(max(len(r["events"]) for r in rows)):
        for (kind, val), idx in _batches(rows, i).items():
            if kind == "clifford":
                uni(ops["cl"][val], idx)
                ncl[idx] += 1
            elif kind == "check":
                uni(ops["checks"][val], idx)
            elif kind == "gate" or (kind == "slot" and val):
                if full_gate is not None:
                    sup(full_gate, idx)
                else:
                    uni(ops["G"], idx)
                    if sup_gate is not None:
                        sup(sup_gate, idx)
    uni(ops["b1"], np.arange(len(rows)))
    fl = np.array([r["flip"] for r in rows])
    if np.any(fl == 1):
        uni(ops["fu"], np.flatnonzero(fl == 1))
    d = np.real(np.einsum("raa->ra", R))
    return fl, d[:, [0, 5, 30, 35]], ncl


def replay_states(rows, ops, slot_map=None):
    """State-vector replay of program rows (pure-state channels); ``slot_map(states)`` is applied after every filled
    slot's gate. Returns (readout flips, final states (rows x 36), unnormalised: the accepted weight is their norm)."""
    st = np.tile(ops["b0"][:, 0], (len(rows), 1))
    for i in range(max(len(r["events"]) for r in rows)):
        for (kind, val), ix in _batches(rows, i).items():
            u = (ops["cl"][val] if kind == "clifford" else ops["checks"][val] if kind == "check"
                 else ops["G"] if kind == "gate" or (kind == "slot" and val) else None)
            if u is not None:
                st[ix] = st[ix] @ u.T
            if slot_map is not None and kind == "slot" and val:
                st[ix] = slot_map(st[ix])
    st = st @ ops["b1"].T
    fl = np.array([r["flip"] for r in rows])
    st[fl == 1] = st[fl == 1] @ ops["fu"].T
    return fl, st


def simulate(n, ops, seeds=(1000, 1001), groups=4, sign=SIGN, slots=16, full_gate=None, sup_gate=None):
    """``replay_density`` of the programs with ``n`` filled slots for each seed, concatenated."""
    res = [replay_density(S.ssb_programs(seed, groups, n, sign, slots)["rows"], ops, full_gate, sup_gate)
           for seed in seeds]
    return tuple(np.concatenate([r[k] for r in res]) for k in range(3))


def read_out(fl, pop, bright_to_dark=0.0, dark_to_bright=0.0):
    """Per readout parity: acceptance and wrong fraction among accepted trials, with per-ion assignment errors
    (level -5/2 is bright). Parity 0 expects both ions bright, parity 1 both dark."""
    pb = {0: 1 - bright_to_dark, 5: dark_to_bright}
    levels = [(0, 0), (0, 5), (5, 0), (5, 5)]
    out = {}
    for par in (0, 1):
        m = fl == par
        acc = pop[m].sum(1)
        pc = np.zeros(m.sum())
        for c, (a, b) in enumerate(levels):
            pa, pbb = (pb[a], pb[b]) if par == 0 else (1 - pb[a], 1 - pb[b])
            pc += pop[m][:, c] * pa * pbb
        out[par] = dict(acceptance=float(acc.mean()), wrong=float((acc - pc).sum() / acc.sum()))
    return out, float(pop.sum(1).mean())


def accepted_wrong_fraction(n, ops, **kwargs):
    """Wrong fraction among accepted trials with ``n`` filled slots, both readout parities pooled."""
    fl, pop, _ = simulate(n, ops, **kwargs)
    par, _ = read_out(fl, pop)
    w = [par[t]["acceptance"] * (fl == t).sum() for t in (0, 1)]
    return (par[0]["wrong"] * w[0] + par[1]["wrong"] * w[1]) / sum(w)


def fit_slope(q, ns):
    """Least-squares slope of q[n] against n."""
    x = np.array(ns, float)
    return float(np.polyfit(x, np.array([q[n] for n in ns]), 1)[0])


def error_per_gate(ops, ns=(0, 8, 16), **kwargs):
    """SSB error per inserted gate: slope of the accepted wrong fraction against the number of filled slots."""
    return fit_slope({n: accepted_wrong_fraction(n, ops, **kwargs) for n in ns}, ns)


def twelve_states(ops, sign=SIGN):
    """The twelve two-ion input states of the programs (the state before the first body slot) and the gate G."""
    G = ideal_gate(ops["E"], sign)
    states = []
    for r in S.ssb_programs(1000, 1, 0, sign)["rows"]:
        psi = ops["b0"][:, 0].copy()
        for kind, val in r["events"]:
            if kind == "clifford":
                psi = ops["cl"][val] @ psi
            elif kind == "gate":
                psi = G @ psi
            else:
                break
        states.append(psi / np.linalg.norm(psi))
    return states, G


def decay_errors(cells):
    """Raw and detected error per inserted gate from {n: (acceptance, correct)}: raw = 1 - exp(slope of log correct),
    detected = 1 - exp(slope of log(correct / acceptance)) against n."""
    keys = sorted(cells)
    n = np.array(keys, float)
    acc = np.array([cells[k][0] for k in keys])
    cor = np.array([cells[k][1] for k in keys])
    return dict(raw=float(-np.expm1(np.polyfit(n, np.log(cor), 1)[0])),
                detected=float(-np.expm1(np.polyfit(n, np.log(cor / acc), 1)[0])))


def state_cells(ops, ns, seeds, groups=8, slots=16, sign=SIGN):
    """{n: (acceptance, correct-and-accepted fraction)} of state-vector replays of the programs with n filled slots,
    each averaged over the program seeds."""
    out = {}
    for n in ns:
        vals = []
        for seed in seeds:
            fl, st = replay_states(S.ssb_programs(seed, groups, n, sign, slots)["rows"], ops)
            pop = np.abs(st[:, [0, 5, 30, 35]]) ** 2
            vals.append((pop.sum(1).mean(), np.where(fl == 0, pop[:, 0], pop[:, 3]).mean()))
        out[n] = tuple(float(x) for x in np.mean(vals, axis=0))
    return out


# ------------------------------------------------------------------ time-resolved field replay
class Sine:
    """Field offset dc + sum_k A_k sin(2 pi f_k t + phi_k) (Hz), with its antiderivative ``I`` (Hz s)."""

    def __init__(self, comps, dc=0.0):
        self.c, self.dc = list(comps), dc

    def __call__(self, t):
        return self.dc + 0.0 * np.asarray(t, float) + sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in self.c)

    def I(self, t):  # noqa: E743
        return self.dc * np.asarray(t, float) + sum(-a / (2 * np.pi * f) * np.cos(2 * np.pi * f * t + p)
                                                    for a, f, p in self.c)


def field_replay(rows, field, timing, field_ff=None, sign=SIGN, dq=0.1):
    """State-vector replay of program rows on a time line with a common Zeeman offset field(t) (Hz) and the RF phase
    feed-forward table field_ff(t) (Hz).

    Every RF pulse is played at the phase of the fed-forward frame: between pulses the state precesses by
    2 pi int (field - field_ff) dt on Jz1 + Jz2; during a pulse it sees the in-pulse detuning field(t) (quantised to
    ``dq`` Hz), less the frame advance of the table over the pulse. Jz^2 pulses, frame updates and the deshelving
    projections commute with the frame error. RF amplitudes are ideal; checks are the four-pulse deferred checks.

    ``timing``: pi_time_s (RF pi time), check_gaps_s (gap after each of the four check pulses), rf_gap_s (gap after a
    Clifford RF pulse), half_gate_s (gate start to its echo pi), gate_s (gate duration), jz2_theta and jz2_time_s
    (Jz^2 pulse duration against its angle). Returns (mean acceptance, wrong fraction among accepted trials)."""
    n = len(rows)
    loop = gate_phase(sign)
    lib, _, a1, a3 = S.library()
    hjz2 = S.jz2_hamiltonian(a1, a3)
    ndiag = NVAL.astype(float)
    pi_time = timing["pi_time_s"]
    cache = {}

    def two_ion(angle, phase, d):
        key = (round(angle, 9), round(phase, 9), round(d, 1))
        if key not in cache:
            u = expm(-1j * (angle * (np.cos(2 * np.pi * phase) * JX + np.sin(2 * np.pi * phase) * JY)
                            + 2 * np.pi * round(d, 1) * rf_pulse_duration(angle, pi_time) * JZ))
            cache[key] = np.kron(u, u)
        return cache[key]

    st = np.zeros((n, 36), complex)
    st[:, 0] = 1
    tlast, tnow = np.zeros(n), np.zeros(n)

    def residual(a, b):
        v = field.I(b) - field.I(a)
        return v - (field_ff.I(b) - field_ff.I(a)) if field_ff is not None else v

    def pulse(idx, angle, phase):
        t = tnow[idx]
        st[idx] *= np.exp(-2j * np.pi * residual(tlast[idx], t)[:, None] * ndiag[None, :])
        dqv = np.round(field(t) / dq) * dq
        for d in set(dqv.tolist()):
            sub = idx[dqv == d]
            st[sub] = st[sub] @ two_ion(angle, round(phase, 4), d).T
        dur = rf_pulse_duration(angle, pi_time)
        tnow[idx] = t + dur
        tlast[idx] = t + dur
        if field_ff is not None:
            st[idx] *= np.exp(2j * np.pi * (field_ff.I(t + dur) - field_ff.I(t))[:, None] * ndiag[None, :])

    pn = np.eye(6)
    pn[1, 1] = pn[2, 2] = 0
    PN = np.kron(pn, pn)
    pulse(np.arange(n), np.pi / 2, 0.0)
    for i in range(max(len(r["events"]) for r in rows)):
        for (kind, val), idx in _batches(rows, i).items():
            if kind == "clifford":
                for op, angle, phase in lib[val]:
                    if op == S.OP_RF:
                        pulse(idx, angle, phase)
                        tnow[idx] += timing["rf_gap_s"]
                    elif op == S.OP_JZ2:
                        w = expm(-1j * angle * hjz2)
                        st[idx] = st[idx] @ np.kron(w, w).T
                        tnow[idx] += float(np.interp(angle, timing["jz2_theta"], timing["jz2_time_s"]))
                    else:
                        w = expm(-1j * angle * JZ)
                        st[idx] = st[idx] @ np.kron(w, w).T
            elif kind == "check":
                for k, (angle, phase) in enumerate(S.check_pulses(val)[:4]):
                    pulse(idx, angle, phase)
                    if k in S.CHECK_DESHELVE_AFTER:
                        st[idx] = st[idx] @ PN.T
                    tnow[idx] += timing["check_gaps_s"][k]
            elif kind == "gate" or (kind == "slot" and val):
                t0 = tnow[idx].copy()
                st[idx] *= loop[None, :]
                tnow[idx] = t0 + timing["half_gate_s"]
                pulse(idx, np.pi, 0.0)
                st[idx] *= loop[None, :]
                tnow[idx] = t0 + timing["gate_s"]
    pulse(np.arange(n), np.pi / 2, 0.5)
    fl = np.array([r["flip"] for r in rows])
    if np.any(fl == 1):
        pulse(np.flatnonzero(fl == 1), np.pi, 0.0)
    out = st[:, [0, 5, 30, 35]]
    acc = np.sum(np.abs(out) ** 2, 1)
    cor = np.where(fl == 1, np.abs(out[:, 3]) ** 2, np.abs(out[:, 0]) ** 2)
    return float(acc.mean()), float(np.sum(acc - cor) / np.sum(acc))


def field_errors(field_at_phase, ff_at_phase, timing, ns, seeds=(1000, 1001), groups=8, slots=16, phases=8,
                 sign=SIGN):
    """``decay_errors`` of ``field_replay`` averaged over ``phases`` uniform mains phases phi and the program seeds;
    ``field_at_phase(phi)`` and ``ff_at_phase(phi)`` give the field and the feed-forward table (``Sine``)."""
    res = {n: [] for n in ns}
    for phi in np.linspace(0, 2 * np.pi, phases, endpoint=False):
        field, ff = field_at_phase(phi), ff_at_phase(phi)
        for n in ns:
            for seed in seeds:
                res[n].append(field_replay(S.ssb_programs(seed, groups, n, sign, slots)["rows"], field, timing, ff,
                                           sign))
    cells = {}
    for n, v in res.items():
        v = np.asarray(v)
        cells[n] = (float(v[:, 0].mean()), float(np.mean(v[:, 0] * (1 - v[:, 1]))))
    return decay_errors(cells)


def gate_error_after_check(sup_err, ops, states, G):
    """One gate G followed by the error channel ``sup_err`` on each input state, then one ideal check (A and D
    averaged): flagged fraction and wrong fraction among accepted trials."""
    out = {}
    for v, name in ((S.CHECK_A, "A"), (S.CHECK_D, "D")):
        K = ops["checks"][v]
        acc = wr = base = 0.0
        for psi in states:
            tgt = G @ psi
            ref = K @ tgt
            base += float(np.real(ref.conj() @ ref))
            ref = ref / np.linalg.norm(ref)
            rho = (sup_err @ np.outer(tgt, tgt.conj()).reshape(1296)).reshape(36, 36)
            rho = K @ rho @ K.conj().T
            a = float(np.real(np.trace(rho)))
            acc += a
            wr += a - float(np.real(ref.conj() @ rho @ ref))
        out[name] = dict(flagged=float(1 - acc / base), wrong_among_accepted=float(wr / acc))
    return dict(flagged=float(np.mean([o["flagged"] for o in out.values()])),
                wrong_among_accepted=float(np.mean([o["wrong_among_accepted"] for o in out.values()])), by_check=out)
