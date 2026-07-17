"""
verify_ffft_vs_qft.py
=====================

Reproducible evidence for the central design decision of the 2D benchmarking
campaign: **the textbook QFT is not the transform that diagonalises free
fermions; the FFFT is.**

Both transforms are applied to the *same* Jordan-Wigner-encoded qubit register
holding a translation-invariant tight-binding Hamiltonian, and we measure how
much Frobenius weight is left off the diagonal.

    off_diag(M) = || M - diag(M) ||_F  /  || M ||_F

    0.0  ->  perfectly diagonal (the transform is the eigenbasis)
    1.0  ->  no diagonal weight at all

Why this matters
----------------
The n-qubit QFT is the DFT over Z_{2^n} acting on the *amplitudes* of the
computational basis. Under Jordan-Wigner the occupation numbers live in the
basis *labels*, not the amplitudes, so the QFT does not implement the fermionic
mode transform c_r^dag -> sum_k U_kr c_k^dag. The FFFT does; it is a Gaussian
(matchgate) circuit, and under JW it additionally needs fermionic swaps to
carry the parity strings.

Expected output (verified):
    2D 2x2 : FFFT ~1e-15   |  QFT ~0.91
    2D 2x3 : FFFT ~1e-15   |  QFT ~0.97
    1D N=4 : FFFT ~1e-16   |  QFT ~0.90

Requires: numpy, scipy.  Runtime: a few seconds.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, logm

np.set_printoptions(precision=4, suppress=True)


# --------------------------------------------------------------------------
# Jordan-Wigner fermionic operators
# --------------------------------------------------------------------------
def jw_operators(N: int):
    """Annihilation operators c_0..c_{N-1} as 2^N x 2^N dense matrices (JW)."""
    I = np.eye(2)
    Z = np.diag([1.0, -1.0])
    sm = np.array([[0.0, 1.0], [0.0, 0.0]])  # |0><1|
    ops = []
    for i in range(N):
        mats = [Z] * i + [sm] + [I] * (N - i - 1)
        M = mats[0]
        for m in mats[1:]:
            M = np.kron(M, m)
        ops.append(M)
    return ops


def build_free_fermion_H(T: np.ndarray, c):
    """H = sum_ij T_ij c_i^dag c_j for a single-particle hopping matrix T."""
    N = len(c)
    H = np.zeros_like(c[0], dtype=complex)
    for i in range(N):
        for j in range(N):
            if abs(T[i, j]) > 1e-14:
                H += T[i, j] * (c[i].conj().T @ c[j])
    return H


def gaussian_unitary(U: np.ndarray, c):
    """Second-quantised Gaussian unitary for a single-particle unitary U.

    With U = exp(K), K anti-Hermitian, the many-body representation is
        cU = exp( sum_ij K_ij c_i^dag c_j ).
    This is exactly the FFFT when U is the (2D) discrete Fourier matrix.
    """
    K = logm(U)
    N = len(c)
    G = np.zeros_like(c[0], dtype=complex)
    for i in range(N):
        for j in range(N):
            if abs(K[i, j]) > 1e-14:
                G += K[i, j] * (c[i].conj().T @ c[j])
    return expm(G)


def qft_matrix(n_qubits: int) -> np.ndarray:
    """Textbook n-qubit QFT as a 2^n x 2^n matrix."""
    d = 2 ** n_qubits
    w = np.exp(2j * np.pi / d)
    return np.array([[w ** (x * y) for y in range(d)] for x in range(d)]) / np.sqrt(d)


def offdiag_weight(M: np.ndarray) -> float:
    """Fraction of Frobenius weight sitting off the diagonal."""
    D = np.diag(np.diag(M))
    return float(np.linalg.norm(M - D) / np.linalg.norm(M))


# --------------------------------------------------------------------------
# Lattices
# --------------------------------------------------------------------------
def tight_binding_2d(Lx: int, Ly: int, t: float = 1.0):
    """Spinless 2D tight-binding hopping matrix, periodic boundaries."""
    N = Lx * Ly
    idx = lambda x, y: x * Ly + y
    T = np.zeros((N, N), dtype=complex)
    for x in range(Lx):
        for y in range(Ly):
            i = idx(x, y)
            for dx, dy in ((1, 0), (0, 1)):
                j = idx((x + dx) % Lx, (y + dy) % Ly)
                if i == j:
                    continue
                T[i, j] += -t
                T[j, i] += -t
    return T


def tight_binding_1d(N: int, t: float = 1.0):
    T = np.zeros((N, N), dtype=complex)
    for i in range(N):
        j = (i + 1) % N
        T[i, j] += -t
        T[j, i] += -t
    return T


def dft_matrix(L: int) -> np.ndarray:
    return np.array([[np.exp(2j * np.pi * k * x / L) for x in range(L)]
                     for k in range(L)]) / np.sqrt(L)


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def run_2d(Lx: int, Ly: int):
    N = Lx * Ly
    T = tight_binding_2d(Lx, Ly)
    c = jw_operators(N)
    H = build_free_fermion_H(T, c)

    # The 2D DFT is separable: U2D = F_x (x) F_y
    U2D = np.kron(dft_matrix(Lx), dft_matrix(Ly))
    assert np.allclose(U2D @ U2D.conj().T, np.eye(N)), "U2D not unitary"

    sp_off = offdiag_weight(U2D @ T @ U2D.conj().T)      # single-particle check
    FFFT = gaussian_unitary(U2D.conj().T, c)             # many-body FFFT
    Q = qft_matrix(N)                                    # many-body textbook QFT

    return {
        "label": f"2D {Lx}x{Ly} (N={N} modes / {N} qubits, PBC)",
        "single_particle": sp_off,
        "raw": offdiag_weight(H),
        "ffft": offdiag_weight(FFFT.conj().T @ H @ FFFT),
        "qft": offdiag_weight(Q.conj().T @ H @ Q),
    }


def run_1d(N: int):
    T = tight_binding_1d(N)
    c = jw_operators(N)
    H = build_free_fermion_H(T, c)
    F = dft_matrix(N)
    FFFT = gaussian_unitary(F.conj().T, c)
    Q = qft_matrix(N)
    return {
        "label": f"1D N={N} (PBC)",
        "single_particle": offdiag_weight(F @ T @ F.conj().T),
        "raw": offdiag_weight(H),
        "ffft": offdiag_weight(FFFT.conj().T @ H @ FFFT),
        "qft": offdiag_weight(Q.conj().T @ H @ Q),
    }


def main():
    rows = []
    for Lx, Ly in [(2, 2), (2, 3), (3, 2)]:
        rows.append(run_2d(Lx, Ly))
    for N in [4, 6]:
        rows.append(run_1d(N))

    print("=" * 78)
    print("Off-diagonal Frobenius weight of the tight-binding Hamiltonian")
    print("(0 = transform IS the eigenbasis;  1 = transform achieves nothing)")
    print("=" * 78)
    print(f"{'system':<34}{'raw H':>10}{'FFFT':>14}{'QFT':>12}")
    print("-" * 78)
    for r in rows:
        print(f"{r['label']:<34}{r['raw']:>10.4f}{r['ffft']:>14.2e}{r['qft']:>12.4f}")
    print("-" * 78)
    print("\nVERDICT")
    print("  * FFFT diagonalises free fermions to machine precision, in 1D and 2D.")
    print("  * The textbook QFT leaves ~90-97% of the weight off-diagonal: it is")
    print("    NOT an approximate eigenbasis, and is not a substitute for the FFFT.")
    print("  * => Fermionic 2D models in this campaign MUST use FFFT (+ fermionic")
    print("       swap networks). Any observed benefit of QFT preprocessing is an")
    print("       optimiser/landscape effect, not basis diagonalisation.\n")

    # machine-checkable assertions
    for r in rows:
        assert r["ffft"] < 1e-10, f"FFFT failed to diagonalise {r['label']}"
        assert r["qft"] > 0.5, f"unexpected: QFT nearly diagonalised {r['label']}"
    print("All assertions passed.")


if __name__ == "__main__":
    main()
