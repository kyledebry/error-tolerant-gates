"""Symmetric stabilizer benchmarking (SSB) programs of the two-ion logical entangling gate.

Each ion carries one logical qubit in its D5/2 manifold (spin 5/2, levels in ascending m). The code of the
benchmarking runs is |0>, |1> = RF(pi/2, 0)|m = -5/2>, |m = +5/2> (``code_isometry``). Conventions:

* RF(theta, phi) = exp(-i theta (cos 2 pi phi Jx + sin 2 pi phi Jy));
* JZ2(theta) = exp(-i theta (-Jz^2 / 2 + a1 Jz + a3 Jz^3)), the Raman Jz^2 pulse with its calibrated odd light shift;
* VZ(a) = exp(-i a Jz), a frame update;
* G = exp(-i s (pi/2) (Jz1 + Jz2)^2) (RF(pi, 0) (x) RF(pi, 0)): two force loops around the RF echo pi.

Single-qubit Cliffords K are applied to both ions at once (K (x) K). Their pulse lists are the programmed control input
``data/inputs/ssb_clifford_pulses.json``, written for the X-basis code; every RF phase is shifted by
``Y_SHIFT`` turns, which maps them onto the code above. Each pulse list is snapped to the exact single-qubit Clifford it
implements in the pulse model (overlap > 0.9997), so the program tables are exact. The twelve symmetric stabilizer
states are the orbit of |00> under {K (x) K, G}; each state is prepared from |00> by the cheapest word [K_b, G, K_a]
and returned to |00> by its own cheapest [K_b, G, K_a] (fewest physical pulses, ``Tables``).

A program (``draw_programs``) is a list of trials in groups of twelve, one per input state, sharing one random body:
preparation, then per slot a random Clifford, an erasure check, the slot (G if the slot is filled, otherwise an empty
slot), a second check, and finally the recovery word. ``inserted`` of the ``slots`` slots are filled, at random
positions. Checks alternate between variants A and D; the last one is A. A trial ends with the readout pulse pair, whose
second half is flipped on a random half of the trials. ``compile_programs`` turns a program into the op arrays the runs
store per scan point (``ssb.fixed_codes.N`` etc.), in the trial order the runs use, and reproduces them from the stored
seed (``tests/test_ssb_programs.py``).
"""
from collections import deque
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

PULSE_FILE = Path(__file__).resolve().parents[2] / "data/inputs/ssb_clifford_pulses.json"
Y_SHIFT = -0.25
NUM_STATES = 12

# Op codes of the compiled programs: RF (angle, phase), JZ2 (angle), VZ (angle), GATE (slot tag), CHECK (variant).
OP_RF, OP_JZ2, OP_VZ, OP_GATE, OP_CHECK = 0, 1, 2, 3, 4
_TYPES = {"RF": OP_RF, "JZ2": OP_JZ2, "VIRTUAL_Z": OP_VZ}
# GATE angle tags: a gate, an empty slot, a filled slot of a diagnostic arm (slot_action other than 'gate').
FIXED_GATE, FIXED_IDLE, FIXED_SLOT_DIAG = 1.5, 4.0, 1.45
SLOT_ACTIONS = ("gate", "echo", "identity")

# Erasure check: decode pi/2, pi, pi, encode pi/2, then a pi pair; the first two pulses are each followed by
# deshelving of the levels m = -3/2, -1/2 (the levels that leave the code). Phases in turns, added to the frame.
CHECK_A, CHECK_B, CHECK_C, CHECK_D = 0, 1, 2, 3
CHECK_RECORD = 8          # phase-field flag of a compiled check: record its fluorescence count
CHECK_ANGLES = (np.pi / 2, np.pi, np.pi, np.pi / 2, np.pi, np.pi)
CHECK_PULSE_PHASES = {
    "A": (0.5, 0.0, 0.5, 0.0, 0.0, 0.5),
    "B": (0.0, 0.0, 0.5, 0.5, 0.0, 0.5),
    "C": (0.5, 0.0, 0.5, 0.0, 0.5, 0.0),
    "D": (0.0, 0.0, 0.5, 0.5, 0.5, 0.0),
}
CHECK_DESHELVE_AFTER = (0, 1)

# Spin-5/2 operators, ascending m.
MVAL = np.linspace(-2.5, 2.5, 6)
_JP = np.diag(np.sqrt(35 / 4 - MVAL[:-1] * (MVAL[:-1] + 1)), -1)
JX = (_JP + _JP.T) / 2
JY = (_JP - _JP.T) / 2j
JZ = np.diag(MVAL)
I6 = np.eye(6)
# m1 + m2 on the two-ion space (ion 1 major).
NVAL = np.rint(np.add.outer(MVAL, MVAL).ravel()).astype(int)


def rf(theta, phi):
    """Ideal RF rotation RF(theta, phi) of one ion (6 x 6)."""
    return expm(-1j * theta * (np.cos(2 * np.pi * phi) * JX + np.sin(2 * np.pi * phi) * JY))


def check_pulses(variant, pair_same=True):
    """(angle, phase) of the six RF pulses of check ``variant`` (0..3 = A..D) in time order; ``pair_same`` plays the
    final pi pair at one phase (the second pulse takes the phase of the first)."""
    phases = list(CHECK_PULSE_PHASES["ABCD"[variant]])
    if pair_same:
        phases[5] = phases[4]
    return tuple(zip(CHECK_ANGLES, phases))


@lru_cache(maxsize=1)
def library():
    """(ops per Clifford as (code, angle, phase) with ``Y_SHIFT`` applied, physical pulses per Clifford, a1, a3).

    Zero-angle frame updates are dropped (they are not played)."""
    data = json.loads(PULSE_FILE.read_text())
    ops = []
    for i in range(24):
        row = []
        for kind, angle, phase in data["cliffords"][f"C{i:02d}"]["pulses"]:
            code = _TYPES[kind]
            if code == OP_VZ and float(angle) == 0.0:
                continue
            row.append((code, float(angle), float(phase) + (Y_SHIFT if code == OP_RF else 0.0)))
        ops.append(tuple(row))
    pulses = tuple(sum(op[0] in (OP_RF, OP_JZ2) for op in row) for row in ops)
    cal = data["calibration"]
    return tuple(ops), pulses, float(cal["a1"]), float(cal["a3"])


def jz2_hamiltonian(a1=0.0, a3=0.0):
    return -JZ @ JZ / 2 + a1 * JZ + a3 * JZ @ JZ @ JZ


def ops_unitary(ops, a1=0.0, a3=0.0):
    """Frame-picture unitary (6 x 6) of a list of (code, angle, phase) ops on one ion."""
    h = jz2_hamiltonian(a1, a3)
    u = np.eye(6, dtype=complex)
    for code, angle, phase in ops:
        if code == OP_RF:
            u = rf(angle, phase) @ u
        elif code == OP_JZ2:
            u = expm(-1j * angle * h) @ u
        elif code == OP_VZ:
            u = expm(-1j * angle * JZ) @ u
    return u


def code_isometry():
    """Code of one ion (6 x 2): columns |0>, |1>."""
    return rf(np.pi / 2, 0.0)[:, [0, 5]]


def gate_unitary(sign):
    """Ideal G on two ions (36 x 36, ion 1 major), echo first."""
    n = np.kron(JZ, I6) + np.kron(I6, JZ)
    return expm(-0.5j * sign * np.pi * n @ n) @ np.kron(rf(np.pi, 0.0), rf(np.pi, 0.0))


def _key(u, digits=6):
    """Hashable key of a matrix up to a global phase."""
    a = np.asarray(u, complex).reshape(-1)
    pivot = a[np.flatnonzero(abs(a) > 1e-6)[0]]
    a = a * np.exp(-1j * np.angle(pivot))
    return tuple(np.round(np.r_[a.real, a.imag], digits) + 0.0)


@lru_cache(maxsize=1)
def clifford_group():
    """The 24 single-qubit Cliffords (up to phase), generated by the X and Y quarter turns."""
    paulis = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]))
    gens = [expm(-0.25j * np.pi * p) for p in paulis]
    group, seen, queue = [np.eye(2, dtype=complex)], {_key(np.eye(2))}, deque([0])
    while queue:
        u = group[queue.popleft()]
        for g in gens:
            c = g @ u
            if _key(c) not in seen:
                seen.add(_key(c))
                group.append(c)
                queue.append(len(group) - 1)
    return group


@lru_cache(maxsize=1)
def logical_cliffords():
    """Exact 2 x 2 Clifford of each pulse list (code basis) and the overlap of the pulse model with it."""
    ops, _, a1, a3 = library()
    c = code_isometry()
    group = clifford_group()
    out, overlaps = [], []
    for row in ops:
        k = c.conj().T @ ops_unitary(row, a1, a3) @ c
        ov = [abs(np.trace(g.conj().T @ k)) / 2 for g in group]
        j = int(np.argmax(ov))
        out.append(group[j])
        overlaps.append(ov[j])
    if len({_key(u) for u in out}) != 24:
        raise ValueError("pulse lists are not 24 distinct Cliffords")
    return tuple(out), tuple(overlaps)


def logical_gate(sign):
    """G on the two-qubit code space (4 x 4)."""
    c2 = np.kron(code_isometry(), code_isometry())
    return c2.conj().T @ gate_unitary(sign) @ c2


class Tables:
    """Twelve-state orbit, permutations of the orbit by K (x) K, G and the echo X (x) X, and the preparation and
    recovery words, for one gate sign."""

    def __init__(self, sign):
        self.sign = sign
        ks, _ = logical_cliffords()
        self.kk = [np.kron(k, k) for k in ks]
        self.g = logical_gate(sign)
        zero = np.zeros(4, complex)
        zero[0] = 1.0
        states, index, queue = [zero], {self.skey(zero): 0}, deque([0])
        while queue:
            s = states[queue.popleft()]
            for u in self.kk + [self.g]:
                t = u @ s
                k = self.skey(t)
                if k not in index:
                    index[k] = len(states)
                    states.append(t)
                    queue.append(index[k])
        if len(states) != NUM_STATES:
            raise ValueError(f"orbit has {len(states)} states")
        self.states, self.index = states, index
        self.k_perm = np.array([self.perm(u) for u in self.kk], dtype=np.int32)
        self.g_perm = np.array(self.perm(self.g), dtype=np.int32)
        c = code_isometry()
        x = c.conj().T @ rf(np.pi, 0.0) @ c
        self.x_perm = np.array(self.perm(np.kron(x, x)), dtype=np.int32)
        _, pulses, *_ = library()
        cost = sorted((pulses[b] + pulses[a], b != 0, a != 0, b, a) for b in range(24) for a in range(24))
        self.prep, self.recovery = [None] * NUM_STATES, [None] * NUM_STATES
        for *_, b, a in cost:
            s = self.k_perm[a][self.g_perm[self.k_perm[b][0]]]
            if self.prep[s] is None:
                self.prep[s] = (b, a)
        for s in range(NUM_STATES):
            for *_, b, a in cost:
                if self.k_perm[a][self.g_perm[self.k_perm[b][s]]] == 0:
                    self.recovery[s] = (b, a)
                    break
        if None in self.prep or None in self.recovery:
            raise ValueError("missing boundary word")

    def skey(self, psi):
        return _key(np.outer(psi, psi.conj()))

    def perm(self, u):
        p = [self.index[self.skey(u @ s)] for s in self.states]
        if sorted(p) != list(range(NUM_STATES)):
            raise ValueError("operation does not permute the orbit")
        return p


@lru_cache(maxsize=2)
def tables(sign):
    return Tables(int(sign))


def draw_programs(seed, trials, slots, inserted, *, placement="spread", sign=1, check_schedule="AD",
                  slot_action="gate"):
    """Random SSB program: ``trials`` (a multiple of 12) trials with ``slots`` body slots, ``inserted`` of them filled.

    The seed is split into four independent streams (body Cliffords, readout flips, slot positions, check variants), so
    every inserted-gate count of one seed shares its bodies and flips. ``placement``: filled slots first ('prefix'),
    last ('suffix') or at random positions per group ('spread'). ``check_schedule``: 'AD' alternates A and D;
    'random_AD' / 'random_ABCD' draws each check. ``slot_action``: logical action of a filled slot (the gate, the RF
    echo alone, or nothing). Returns dict(rows=[dict(group, initial, terminal, flip, mask, events)], cliffords, ...);
    events are ('clifford', k), ('gate', 1), ('check', variant), ('slot', filled).
    """
    if trials <= 0 or trials % NUM_STATES or slots < 0 or not 0 <= inserted <= slots:
        raise ValueError("need a positive multiple of 12 trials, slots >= 0 and 0 <= inserted <= slots")
    if placement not in ("prefix", "suffix", "spread") or check_schedule not in ("AD", "random_AD", "random_ABCD"):
        raise ValueError("unknown placement or check schedule")
    if slot_action not in SLOT_ACTIONS:
        raise ValueError("unknown slot action")
    body_rng, flip_rng, position_rng, check_rng = (np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(4))
    t = tables(sign)
    slot_perm = {"gate": t.g_perm, "echo": t.x_perm, "identity": np.arange(NUM_STATES)}[slot_action]
    body = body_rng.integers(24, size=(trials // NUM_STATES, slots))
    flips = flip_rng.integers(2, size=trials)
    rows = []
    for group, cliffords in enumerate(body):
        order = (np.arange(slots) if placement == "prefix" else np.arange(slots)[::-1] if placement == "suffix"
                 else position_rng.permutation(slots))
        mask = np.zeros(slots, bool)
        mask[order[:inserted]] = True
        variants = (np.tile([CHECK_A, CHECK_D], slots) if check_schedule == "AD" else
                    check_rng.choice([CHECK_A, CHECK_D] if check_schedule == "random_AD" else [0, 1, 2, 3], 2 * slots))
        for initial in range(NUM_STATES):
            b, a = t.prep[initial]
            events = [("clifford", b), ("gate", 1), ("clifford", a)]
            state = initial
            for j, (k, active) in enumerate(zip(cliffords, mask)):
                events.extend([("clifford", int(k)), ("check", int(variants[2 * j])), ("slot", int(active)),
                               ("check", int(variants[2 * j + 1]))])
                state = t.k_perm[k, state]
                if active:
                    state = slot_perm[state]
            b, a = t.recovery[state]
            events.extend([("clifford", b), ("gate", 1), ("clifford", a)])
            rows.append(dict(group=group, initial=initial, terminal=int(state), flip=int(flips[len(rows)]),
                             mask=mask.tolist(), events=events))
    return dict(seed=seed, slots=slots, inserted=inserted, placement=placement, sign=sign, cliffords=body.tolist(),
                check_schedule=check_schedule, rows=rows)


def terminal_check_a(program):
    """Set the last check of every row to variant A (the schedule of the runs), in place; returns the program."""
    for row in program["rows"]:
        checks = [i for i, (kind, _) in enumerate(row["events"]) if kind == "check"]
        if checks:
            row["events"][checks[-1]] = ("check", CHECK_A)
    return program


def ssb_programs(seed, groups, inserted, sign=-1, slots=16):
    """Program of ``groups`` groups of twelve trials in the layout of the runs (spread placement, A/D checks, final A)."""
    return terminal_check_a(draw_programs(seed, NUM_STATES * groups, slots, inserted, placement="spread",
                                          check_schedule="AD", sign=sign))


def compile_programs(seed, trials, slots, inserted, placement="spread", sign=1, slot_action="gate"):
    """Op arrays of one scan point as the runs store them, in acquisition order.

    Returns (codes, angles, phases, lengths, initial states, readout flips, record): op arrays of shape (trials, longest
    trial), padded with code -1; a GATE op carries ``FIXED_GATE`` (gate), ``FIXED_IDLE`` (empty slot) or
    ``FIXED_SLOT_DIAG``; a CHECK op carries its variant with the ``CHECK_RECORD`` flag in the phase field. The trials of
    each group of twelve are put in a random order drawn from (seed, 20261103). ``record`` holds the body Cliffords,
    slot masks, check variants per trial, initial states, readout flips and the trial order.
    """
    if trials <= 0 or trials % 24:
        raise ValueError("use complete groups of 24 trials")
    if not 0 <= slots <= 16:
        raise ValueError("use 0..16 slots")
    p = terminal_check_a(draw_programs(seed, trials, slots, inserted, placement=placement, sign=sign,
                                       check_schedule="AD", slot_action=slot_action))
    slot_tag = FIXED_GATE if slot_action == "gate" else FIXED_SLOT_DIAG
    lib = library()[0]
    rows, checks = [], []
    for row in p["rows"]:
        ops, variants = [], []
        for kind, value in row["events"]:
            if kind == "clifford":
                ops.extend(lib[value])
            elif kind == "check":
                ops.append((OP_CHECK, 0.0, float(value | CHECK_RECORD)))
                variants.append(int(value))
            elif kind == "gate":
                ops.append((OP_GATE, FIXED_GATE, 0.0))
            else:
                ops.append((OP_GATE, slot_tag if value else FIXED_IDLE, 0.0))
        rows.append(ops)
        checks.append(variants)
    width = max(map(len, rows))
    codes = np.full((trials, width), -1, np.int32)
    angles = np.zeros((trials, width))
    phases = np.zeros((trials, width))
    for i, row in enumerate(rows):
        codes[i, :len(row)] = [op[0] for op in row]
        angles[i, :len(row)] = [op[1] for op in row]
        phases[i, :len(row)] = [op[2] for op in row]
    lengths = np.array(list(map(len, rows)), np.int32)
    states = np.tile(np.arange(NUM_STATES, dtype=np.int32), trials // NUM_STATES)
    flips = np.array([r["flip"] for r in p["rows"]], np.int32)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261103]))
    order = np.concatenate([NUM_STATES * g + rng.permutation(NUM_STATES) for g in range(trials // NUM_STATES)])
    record = dict(seed=int(seed), trials=trials, slots=slots, inserted=inserted, slot_action=slot_action,
                  placement=placement, cliffords=p["cliffords"],
                  masks=[p["rows"][NUM_STATES * g]["mask"] for g in range(trials // NUM_STATES)],
                  initial=states[order].tolist(), readout_codes=flips[order].tolist(), trial_order=order.tolist(),
                  checks=[checks[i] for i in order])
    return codes[order], angles[order], phases[order], lengths[order], states[order], flips[order], record
