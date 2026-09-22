# -*- coding: utf-8 -*-
"""Pauli algebra, fast Pauli decomposition, and measurement-basis grouping.

Everything here is exact linear algebra; no sampling, no fitting, no thresholds
beyond an explicit numerical tolerance for discarding zero coefficients.
"""
from __future__ import annotations
import numpy as np, itertools

I2 = np.eye(2, dtype=complex)
X  = np.array([[0, 1], [1, 0]], dtype=complex)
Y  = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z  = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}
LABELS = "IXYZ"


def pauli_matrix(s: str) -> np.ndarray:
    """Dense matrix of a Pauli string, qubit 0 leftmost (matches qft_vqe)."""
    M = PAULI[s[0]]
    for ch in s[1:]:
        M = np.kron(M, PAULI[ch])
    return M


def dense_from_terms(terms, n: int) -> np.ndarray:
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for s, c in terms:
        H += c * pauli_matrix(s)
    return H


def pauli_decompose(M: np.ndarray, tol: float = 1e-10):
    """Exact Pauli decomposition in O(4^n * n).

    Returns list of (pauli_string, coeff) with |coeff| > tol. Coefficients are
    real for Hermitian M; the imaginary residual is returned for verification.
    """
    d = M.shape[0]
    n = int(round(np.log2(d)))
    assert 2 ** n == d, "matrix dimension must be a power of two"
    # T[p, r*2+c] = P_p[c, r] / 2  so that contracting gives Tr(P M)/2^n
    T = np.empty((4, 4), dtype=complex)
    for p, lab in enumerate(LABELS):
        P = PAULI[lab]
        for r in range(2):
            for c in range(2):
                T[p, r * 2 + c] = P[c, r] / 2.0
    # interleave row/col indices per qubit: (r0,c0,r1,c1,...)
    A = M.reshape([2] * (2 * n))
    perm = []
    for k in range(n):
        perm += [k, n + k]
    A = A.transpose(perm).reshape([4] * n)
    for ax in range(n):
        A = np.tensordot(T, A, axes=([1], [ax]))
        A = np.moveaxis(A, 0, ax)
    imag_residual = float(np.abs(A.imag).max()) if A.size else 0.0
    out = []
    for idx in np.argwhere(np.abs(A) > tol):
        s = "".join(LABELS[i] for i in idx)
        out.append((s, complex(A[tuple(idx)])))
    out.sort(key=lambda t: -abs(t[1]))
    return out, imag_residual


# ---------------------------------------------------------------- commutation
def qubit_wise_commute(a: str, b: str) -> bool:
    """True if a and b can be measured in ONE shared single-qubit basis setting."""
    return all(x == "I" or y == "I" or x == y for x, y in zip(a, b))


def commute(a: str, b: str) -> bool:
    """True if the two Pauli operators commute (general, not qubit-wise)."""
    anti = sum(1 for x, y in zip(a, b) if x != "I" and y != "I" and x != y)
    return anti % 2 == 0


def group_terms(strings, relation) -> list[list[int]]:
    """Largest-first greedy colouring of the compatibility graph.

    Deterministic: ties broken by index, so the result is reproducible.
    Greedy colouring gives an upper bound on the true minimum; we report it as
    such and never claim it is optimal.
    """
    m = len(strings)
    order = sorted(range(m), key=lambda i: (-sum(1 for ch in strings[i] if ch != "I"), i))
    groups: list[list[int]] = []
    for i in order:
        placed = False
        for g in groups:
            if all(relation(strings[i], strings[j]) for j in g):
                g.append(i); placed = True; break
        if not placed:
            groups.append([i])
    return [sorted(g) for g in groups]


def group_basis(strings, group) -> str:
    """The per-qubit measurement basis for a qubit-wise-commuting group.

    Returns a string over {X,Y,Z,.} where '.' means the qubit is unconstrained
    (identity on every term in the group) and may be measured in any basis.
    """
    n = len(strings[0])
    out = ["."] * n
    for i in group:
        for q, ch in enumerate(strings[i]):
            if ch != "I":
                if out[q] == ".":
                    out[q] = ch
                elif out[q] != ch:
                    raise ValueError("group is not qubit-wise commuting")
    return "".join(out)


def rotation_gates(basis: str) -> dict:
    """Single-qubit gates needed before a Z-basis readout, per qubit.

    X -> Hadamard ; Y -> S^dag then Hadamard ; Z or '.' -> nothing.
    """
    need = {"X": "H", "Y": "S+H", "Z": "-", ".": "-"}
    return {q: need[b] for q, b in enumerate(basis)}


# ------------------------------------------------- fast operator application
_P1 = {"I": I2, "X": X, "Y": Y, "Z": Z}


def apply_pauli_string(s: str, psi: np.ndarray) -> np.ndarray:
    """Apply a Pauli string to a statevector in O(n 2^n), no dense matrices."""
    n = len(s)
    v = psi.reshape([2] * n)
    for q, ch in enumerate(s):
        if ch == "I":
            continue
        v = np.tensordot(_P1[ch], v, axes=([1], [q]))
        v = np.moveaxis(v, 0, q)
    return v.reshape(-1)


def sparse_hamiltonian(terms, n):
    """Sparse CSR Hamiltonian from a Pauli term list."""
    import scipy.sparse as sp
    S = {"I": sp.identity(2, format="csr", dtype=complex),
         "X": sp.csr_matrix(X), "Y": sp.csr_matrix(Y), "Z": sp.csr_matrix(Z)}
    H = sp.csr_matrix((2 ** n, 2 ** n), dtype=complex)
    for s, c in terms:
        M = S[s[0]]
        for ch in s[1:]:
            M = sp.kron(M, S[ch], format="csr")
        H = H + c * M
    return H.tocsr()
