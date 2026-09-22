# -*- coding: utf-8 -*-
"""Jordan-Wigner fermionic operators, built exactly as the repo's own
verify_ffft_vs_qft.py builds them, so the two analyses are comparable."""
from __future__ import annotations
import numpy as np

def jw_operators(N: int):
    I = np.eye(2); Z = np.diag([1.0, -1.0]); sm = np.array([[0.0, 1.0], [0.0, 0.0]])
    ops = []
    for i in range(N):
        mats = [Z] * i + [sm] + [I] * (N - i - 1)
        M = mats[0]
        for m in mats[1:]:
            M = np.kron(M, m)
        ops.append(M.astype(complex))
    return ops

def free_fermion_H(T: np.ndarray, c):
    N = len(c)
    H = np.zeros_like(c[0], dtype=complex)
    for i in range(N):
        for j in range(N):
            if abs(T[i, j]) > 1e-14:
                H += T[i, j] * (c[i].conj().T @ c[j])
    return H

def hopping_matrix(N: int, t: float = 1.0, periodic: bool = False):
    T = np.zeros((N, N), dtype=complex)
    for i in range(N - 1):
        T[i, i + 1] += -t; T[i + 1, i] += -t
    if periodic and N > 2:
        T[N - 1, 0] += -t; T[0, N - 1] += -t
    return T
