"""Exact identities used in the report, checked numerically (dense matrices, small n).

1. QFT|0...0> = |+...+> for the standard, approximate, fractional and AQFT2Frac variants (n = 3..6).
2. The forward CNOT ladder F (CNOT(0,1) first) is the running-parity map in the computational basis and
   the local map x_k -> x_k xor x_{k+1} in the Hadamard (+/-) basis (n = 3..7).
3. The reversed ladder (Qiskit 'reverse_linear') satisfies Rev = R H F H R, with R the mirror of the chain
   and H a Hadamard on every qubit (n = 3..7).
4. Ring MPO (mps_compress.ham_mpo, periodic=True) equals the dense ring Hamiltonian (all 11 problems, n = 3..8).
Writes ../results/identities.json.
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, pauli_terms
from mps_compress import ham_mpo


def cnot(n, c, t):
    M = np.zeros((2 ** n, 2 ** n))
    for x in range(2 ** n):
        b = [(x >> (n - 1 - k)) & 1 for k in range(n)]
        if b[c]:
            b[t] ^= 1
        M[sum(v << (n - 1 - k) for k, v in enumerate(b)), x] = 1
    return M


def perm(n, f):
    M = np.zeros((2 ** n, 2 ** n))
    for x in range(2 ** n):
        b = [(x >> (n - 1 - k)) & 1 for k in range(n)]
        M[sum(int(v) << (n - 1 - k) for k, v in enumerate(f(b))), x] = 1
    return M


def hadamards(n):
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    out = h
    for _ in range(n - 1):
        out = np.kron(out, h)
    return out


def qft_on_zero(n, approx_k=None, alpha=1.0):
    """The benchmark's _qft_core acting on |0...0> (dense), swaps included."""
    psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    def one(U, q):
        return np.kron(np.kron(np.eye(2 ** q), U), np.eye(2 ** (n - q - 1)))

    for j in range(n):
        psi = one(h, j) @ psi
        for k in range(j + 1, n):
            d = k - j
            if approx_k is not None and d > approx_k:
                continue
            phase = np.exp(1j * alpha * np.pi / 2 ** d)
            for x in range(2 ** n):
                if (x >> (n - 1 - j)) & 1 and (x >> (n - 1 - k)) & 1:
                    psi[x] *= phase
    return psi[np.argsort([int(format(x, f"0{n}b")[::-1], 2) for x in range(2 ** n)])]


def dense(model, n, p, d, periodic):
    P = {"X": np.array([[0, 1], [1, 0]], dtype=complex), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1.0, -1.0]).astype(complex)}
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for c, fs in pauli_terms(model, n, p, d, periodic=periodic):
        ops = {w: P[s] for s, w in fs}
        M = np.array([[1.0 + 0j]])
        for k in range(n):
            M = np.kron(M, ops.get(k, np.eye(2)))
        H += c * M
    return H.real


def mpo_dense(W):
    T = W[0]
    for M in W[1:]:
        T = np.einsum("a...b,bstc->a...stc", T, M)
    T = T[0, ..., 0]
    n = T.ndim // 2
    order = [2 * i for i in range(n)] + [2 * i + 1 for i in range(n)]
    return T.transpose(order).reshape(2 ** n, 2 ** n)


def main():
    out = {}
    plus = {n: np.ones(2 ** n) / np.sqrt(2 ** n) for n in range(3, 7)}
    out["qft_on_zero_is_plus"] = all(np.allclose(qft_on_zero(n, k, a), plus[n])
                                     for n in range(3, 7) for k, a in ((None, 1.0), (2, 1.0), (None, 0.5), (2, 0.5)))
    loc, par, rev = True, True, True
    for n in range(3, 8):
        F = np.eye(2 ** n); Rv = np.eye(2 ** n)
        for k in range(n - 1):
            F = cnot(n, k, k + 1) @ F
        for k in reversed(range(n - 1)):
            Rv = cnot(n, k, k + 1) @ Rv
        H = hadamards(n)
        R = perm(n, lambda b: b[::-1])
        par &= np.allclose(F, perm(n, lambda b: list(np.cumsum(b) % 2)))
        loc &= np.allclose(H @ F @ H, perm(n, lambda b: [b[k] ^ b[k + 1] for k in range(n - 1)] + [b[n - 1]]))
        rev &= np.allclose(Rv, R @ H @ F @ H @ R)
    out["forward_ladder_is_running_parity"] = bool(par)
    out["forward_ladder_is_local_in_hadamard_basis"] = bool(loc)
    out["reverse_ladder_equals_R_H_F_H_R"] = bool(rev)
    worst = 0.0
    for (m, p, d) in PROBLEMS:
        for n in range(3, 9):
            worst = max(worst, float(np.abs(mpo_dense(ham_mpo(m, n, p, d, periodic=True)) - dense(m, n, p, d, True)).max()))
    out["ring_mpo_vs_dense_max_abs_diff"] = worst
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "identities.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
