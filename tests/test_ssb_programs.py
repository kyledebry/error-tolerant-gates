"""Checks of the SSB program generator: the Clifford library, the twelve input states, and the regeneration of the
compiled programs stored in the SSB block RID 147781 (20 Nov 2026) from their stored seeds."""
import json
import re

import h5py
import numpy as np

from src.data.loader import fetch_experiment
from src.simulation import ssb_programs as S

BLOCK_RID = 147781


def test_library_is_the_clifford_group():
    ks, overlaps = S.logical_cliffords()
    group = {S._key(g) for g in S.clifford_group()}
    assert len(group) == 24
    assert {S._key(k) for k in ks} == group
    assert min(overlaps) > 0.9997
    # closed under multiplication
    for a in ks:
        for b in ks:
            assert S._key(a @ b) in group
    # every library entry maps the Pauli group to itself
    paulis = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)]
    for k in ks:
        for p in paulis:
            q = k @ p @ k.conj().T
            assert any(np.allclose(q, s * r) for r in paulis for s in (1, -1))


def test_input_states_are_stabilizer_states():
    t = S.tables(-1)
    assert len(t.states) == S.NUM_STATES
    x, y, z, i2 = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]), np.eye(2))
    paulis = [np.kron(a, b) for a in (i2, x, y, z) for b in (i2, x, y, z)]
    for psi in t.states:
        # a two-qubit pure state is a stabilizer state iff the squared Pauli expectations sum to 4
        expect = [abs(psi.conj() @ p @ psi) ** 2 for p in paulis]
        assert abs(sum(expect) - 4) < 1e-9
        assert sorted(np.round(expect, 9))[-4:] == [1.0] * 4
        # symmetric under exchange of the two qubits
        swap = psi.reshape(2, 2).T.ravel()
        assert abs(abs(swap.conj() @ psi) - 1) < 1e-9
    # preparation and recovery words reach their states
    for s, (b, a) in enumerate(t.prep):
        assert t.k_perm[a][t.g_perm[t.k_perm[b][0]]] == s
    for s, (b, a) in enumerate(t.recovery):
        assert t.k_perm[a][t.g_perm[t.k_perm[b][s]]] == 0
    # both gate signs give the same tables
    u = S.tables(1)
    assert np.array_equal(u.k_perm, t.k_perm) and np.array_equal(u.g_perm, t.g_perm)
    assert u.prep == t.prep and u.recovery == t.recovery


def test_regenerate_stored_programs():
    with h5py.File(fetch_experiment(BLOCK_RID), "r") as f:
        d = f["datasets"]
        points = sorted(int(m.group(1)) for k in d for m in [re.fullmatch(r"ssb\.fixed_program\.(\d+)", k)] if m)
        assert len(points) == 30
        for n in points:
            rec = json.loads(d[f"ssb.fixed_program.{n}"][()])
            codes, angles, phases, lengths, states, flips, record = S.compile_programs(
                rec["seed"], rec["trials"], rec["slots"], rec["inserted"], placement=rec["placement"],
                slot_action=rec["slot_action"])
            assert np.array_equal(codes, d[f"ssb.fixed_codes.{n}"][()])
            assert np.array_equal(lengths, d[f"ssb.fixed_lengths.{n}"][()])
            np.testing.assert_allclose(angles, d[f"ssb.fixed_angles_requested.{n}"][()], rtol=0, atol=1e-12)
            np.testing.assert_allclose(phases, d[f"ssb.fixed_phases.{n}"][()], rtol=0, atol=1e-12)
            for key in ("cliffords", "masks", "initial", "readout_codes", "trial_order", "checks"):
                assert record[key] == rec[key], key
