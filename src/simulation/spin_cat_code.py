"""Spin-5/2 operators, the Jx eigenbasis, the phase-fixed spin-cat code with its recovery, and the raw,
error-detected and ideal-QEC errors of a spin-motion purification.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple
import numpy as np
from scipy.linalg import expm


def spin_matrices(j: float = 2.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense spin-J matrices Jx, Jy, Jz in the standard Jz eigenbasis.

    Default j = 5/2 (dimension 6).
    The basis ordering is m = [+j, +(j-1), ..., -j].
    """
    dim = int(round(2 * j + 1))
    m_vals = np.linspace(j, -j, dim)

    # J+ operator: J+|m> = sqrt(j(j+1) - m(m+1)) |m+1>
    # Since basis is ordered with decreasing m, |m+1> is at idx - 1.
    jp = np.zeros((dim, dim), dtype=np.complex128)
    for idx, m in enumerate(m_vals):
        if idx > 0:
            jp[idx - 1, idx] = np.sqrt(j * (j + 1) - m * (m + 1))

    jm = jp.conj().T
    jx = (jp + jm) / 2.0
    jy = (jp - jm) / (2.0j)
    jz = np.diag(m_vals.astype(np.complex128))

    return jx, jy, jz


@lru_cache(maxsize=1)
def spin_cat_recovery() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Phase-fixed spin-5/2 code and CPTP recovery for {I, Jz, Jz²}.

    Each 2x6 Kraus operator maps one orthogonal syndrome into a logical qubit.
    Constructing syndrome vectors from the codewords fixes their relative
    phases; arbitrary Jx eigenvector phases would change recovered coherences.
    """
    _, jy, jz = spin_matrices()
    code = expm(-0.5j * np.pi * jy)[:, [0, 5]]
    e1 = jz @ code / np.sqrt(5.0 / 4.0)
    e2 = (jz @ jz - 1.25 * np.eye(6)) @ code / np.sqrt(2.5)
    return code, tuple(e.conj().T for e in (code, e1, e2))


def spin_cat_bell_target() -> np.ndarray:
    code, _ = spin_cat_recovery()
    return (np.kron(code[:, 0], code[:, 0])
            - 1j * np.kron(code[:, 1], code[:, 1])) / np.sqrt(2.0)


def analyze_spin_cat_purification(amplitudes: np.ndarray, target: np.ndarray) -> dict:
    """Raw, detected and ideal-QEC errors of a spin-motion purification.

    Rows index the 36 Jz spin states; columns index orthogonal motional states.
    Recovery sums all nine local syndrome pairs without discarding shots.
    Orthogonal-state norms avoid subtracting almost-unit fidelities.
    """
    amplitudes, target = np.asarray(amplitudes), np.asarray(target)
    if amplitudes.ndim != 2 or amplitudes.shape[0] != 36 or target.shape != (36,):
        raise ValueError("Expected 36-by-motion amplitudes and a 36-component target")
    if not np.all(np.isfinite(amplitudes)) or not np.all(np.isfinite(target)):
        raise ValueError("State and target must be finite")
    if not np.isclose(np.linalg.norm(amplitudes)**2, 1., rtol=0, atol=1e-8):
        raise ValueError("Spin-motion state must be normalized")
    if not np.isclose(np.vdot(target, target).real, 1., rtol=0, atol=1e-10):
        raise ValueError("Target must be normalized")
    code, kraus = spin_cat_recovery()
    c2 = np.kron(code, code)
    logical_target = c2.conj().T @ target
    if not np.isclose(np.vdot(logical_target, logical_target).real, 1., rtol=0, atol=1e-10):
        raise ValueError("Target must lie in the spin-cat code")

    def wrong_probability(state, reference):
        residual = state - reference[:, None] * (reference.conj() @ state)[None, :]
        return float(np.linalg.norm(residual)**2)

    raw_error = wrong_probability(amplitudes, target)
    logical = c2.conj().T @ amplitudes
    survival = float(np.linalg.norm(logical)**2)
    post_error = wrong_probability(logical, logical_target) / survival if survival > 0 else None
    qec_error, recovered_trace = 0., 0.
    by_syndrome = {}
    for i, k1 in enumerate(kraus):
        for j, k2 in enumerate(kraus):
            corrected = np.kron(k1, k2) @ amplitudes
            error = wrong_probability(corrected, logical_target)
            by_syndrome[f"{i}_{j}"] = error
            qec_error += error
            recovered_trace += float(np.linalg.norm(corrected)**2)
    return dict(fidelity=float(np.clip(1-raw_error, 0, 1)),
                infidelity=float(np.clip(raw_error, 0, 1)),
                erasure_probability=float(np.clip(np.linalg.norm(amplitudes-c2@logical)**2, 0, 1)),
                postselected_infidelity=float(np.clip(post_error, 0, 1)) if post_error is not None else None,
                error_corrected_fidelity=float(np.clip(1-qec_error, 0, 1)),
                error_corrected_infidelity=float(np.clip(qec_error, 0, 1)),
                qec_recovered_trace=recovered_trace,
                qec_error_by_syndrome=by_syndrome)


def jx_eigenbasis_unitary(j: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the unitary matrix U mapping from Jz basis to Jx eigenbasis.

    Columns of U are eigenvectors of Jx ordered by decreasing eigenvalue
    m_x = [+5/2, +3/2, +1/2, -1/2, -3/2, -5/2] (for j = 5/2).

    Returns:
        U: (dim, dim) unitary matrix where |m_x> = U[:, idx] in the Jz basis.
        eigenvalues: (dim,) array of eigenvalues in decreasing order.
    """
    jx, _, _ = spin_matrices(j)
    w, v = np.linalg.eigh(jx)

    # Sort descending
    sort_idx = np.argsort(w)[::-1]
    w_sorted = w[sort_idx]
    v_sorted = v[:, sort_idx]

    # Deterministic phase convention: first max-abs component has phase 0
    for col in range(v_sorted.shape[1]):
        vec = v_sorted[:, col]
        max_idx = np.argmax(np.abs(vec))
        phase = np.angle(vec[max_idx])
        v_sorted[:, col] = vec * np.exp(-1j * phase)

    return v_sorted, w_sorted
