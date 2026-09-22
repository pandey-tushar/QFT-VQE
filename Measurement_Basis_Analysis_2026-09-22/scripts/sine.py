# -*- coding: utf-8 -*-
"""The transform the open chain actually needs: a fermionic SINE transform.

An open (hard-wall) tight-binding chain is not translation invariant, so its
single-particle eigenvectors are standing waves
    v_k[j] = sqrt(2/(N+1)) sin((j+1)(k+1) pi / (N+1)),
i.e. a discrete sine transform (DST-I), not a DFT. The corresponding Gaussian
(matchgate) circuit is the fermionic sine transform, FSFT.
"""
from __future__ import annotations
import sys, numpy as np
sys.path.insert(0, "/tmp/qftmb/repo")
import pennylane as qml


def dst_matrix(n: int) -> np.ndarray:
    """DST-I basis: columns are the open-chain single-particle eigenvectors."""
    j = np.arange(1, n + 1)[:, None]
    k = np.arange(1, n + 1)[None, :]
    return np.sqrt(2.0 / (n + 1)) * np.sin(j * k * np.pi / (n + 1))


def dft_matrix(n: int) -> np.ndarray:
    j = np.arange(n)[:, None]; k = np.arange(n)[None, :]
    return np.exp(2j * np.pi * j * k / n) / np.sqrt(n)


def gaussian_matrix(U: np.ndarray, n: int) -> np.ndarray:
    """Many-body matrix of the Gaussian circuit for single-particle unitary U."""
    return np.asarray(qml.matrix(
        lambda: qml.BasisRotation(wires=list(range(n)), unitary_matrix=U),
        wire_order=list(range(n)))())


def fsft_matrix(n: int) -> np.ndarray:
    return gaussian_matrix(dst_matrix(n).astype(complex), n)


def tight_binding_terms(n: int, t: float = 1.0, periodic: bool = False):
    """Same convention as qft_vqe: -0.5t (XX + YY) per bond."""
    terms = []
    bonds = [(i, i + 1) for i in range(n - 1)]
    if periodic and n > 2:
        bonds.append((n - 1, 0))
    for i, j in bonds:
        for pl in ("X", "Y"):
            s = list("I" * n); s[i] = pl; s[j] = pl
            terms.append(("".join(s), -0.5 * t))
    return terms
