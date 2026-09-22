# -*- coding: utf-8 -*-
"""Dense matrices for every transform, taken from the benchmarked circuit code.

We do NOT re-implement the transforms: we import qft_vqe.circuits and ask
PennyLane for the matrix of the exact gate sequence that produced the committed
results, so this analysis describes the circuits that were actually run.
"""
from __future__ import annotations
import sys, numpy as np
sys.path.insert(0, "/tmp/qftmb/repo")
import pennylane as qml
from qft_vqe import circuits as C


def _mat(fn, n: int) -> np.ndarray:
    return np.asarray(qml.matrix(fn, wire_order=list(range(n)))())


def transform_matrix(name: str, n: int) -> np.ndarray:
    """Forward matrix F for the named transform on n qubits."""
    w = list(range(n))
    if name == "QFT":
        return _mat(lambda: qml.QFT(wires=w), n)
    if name == "AQFT2":
        return _mat(lambda: C.aqft(w, k_max=2, inverse=False), n)
    if name == "AQFT3":
        return _mat(lambda: C.aqft(w, k_max=3, inverse=False), n)
    if name == "FracQFT-a05":
        return _mat(lambda: C.fractional_qft(w, alpha=0.5, inverse=False), n)
    if name == "FFFT":
        return _mat(lambda: C.ffft(w, inverse=False), n)
    if name == "Hadamard-layer":
        return _mat(lambda: [qml.Hadamard(wires=i) for i in w] and None, n)
    if name == "None":
        return np.eye(2 ** n, dtype=complex)
    raise ValueError(f"unknown transform {name!r}")


TRANSFORMS = ["None", "QFT", "AQFT2", "AQFT3", "FracQFT-a05", "FFFT", "Hadamard-layer"]


def rotated_hamiltonian(H: np.ndarray, F: np.ndarray, arm: str) -> np.ndarray:
    """The operator that is effectively measured, for each circuit arm.

    The circuits keep the observable fixed at H and put the transform in the
    state. Moving the transform onto the observable gives an equivalent picture:

        Only-After   : state = F^dag U|0>   ->  measure  F H F^dag
        HRotated     : state = F   U|0>     ->  measure  F^dag H F
        Sandwich     : state = F^dag U F|0> ->  measure  F H F^dag (from ref F|0>)
        Only-Before  : state = U F|0>       ->  observable unchanged
    """
    if arm in ("Only-After", "Sandwich"):
        return F @ H @ F.conj().T
    if arm == "HRotated":
        return F.conj().T @ H @ F
    if arm in ("Only-Before", "None"):
        return H
    raise ValueError(f"unknown arm {arm!r}")
