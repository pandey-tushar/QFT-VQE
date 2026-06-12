from __future__ import annotations

import numpy as np
import pennylane as qml
from typing import Callable


# ---------------------------------------------------------------------------
# Term-list builders  (each returns list of (pauli_string, coefficient))
# ---------------------------------------------------------------------------

def build_tight_binding(n: int, t: float = 1.0, **_) -> list[tuple[str, float]]:
    terms = []
    for i in range(n - 1):
        xx = list("I" * n); xx[i] = "X"; xx[i + 1] = "X"
        yy = list("I" * n); yy[i] = "Y"; yy[i + 1] = "Y"
        terms.append(("".join(xx), -0.5 * t))
        terms.append(("".join(yy), -0.5 * t))
    return terms


def build_heisenberg_xxx(n: int, J: float = 1.0, **_) -> list[tuple[str, float]]:
    terms = []
    for i in range(n - 1):
        for pauli in "XYZ":
            op = list("I" * n); op[i] = pauli; op[i + 1] = pauli
            terms.append(("".join(op), J))
    return terms


def build_xy_model(n: int, J: float = 1.0, **_) -> list[tuple[str, float]]:
    terms = []
    for i in range(n - 1):
        for pauli in "XY":
            op = list("I" * n); op[i] = pauli; op[i + 1] = pauli
            terms.append(("".join(op), J))
    return terms


def build_xxz_model(n: int, Jxy: float = 1.0, Jz: float = 0.5, **_) -> list[tuple[str, float]]:
    terms = []
    for i in range(n - 1):
        for pauli in "XY":
            op = list("I" * n); op[i] = pauli; op[i + 1] = pauli
            terms.append(("".join(op), Jxy))
        zz = list("I" * n); zz[i] = "Z"; zz[i + 1] = "Z"
        terms.append(("".join(zz), Jz))
    return terms


def build_transverse_ising(n: int, J: float = 1.0, h: float = 3.0, **_) -> list[tuple[str, float]]:
    terms = []
    for i in range(n - 1):
        zz = list("I" * n); zz[i] = "Z"; zz[i + 1] = "Z"
        terms.append(("".join(zz), -J))
    for i in range(n):
        x = list("I" * n); x[i] = "X"
        terms.append(("".join(x), -h))
    return terms


HAMILTONIAN_BUILDERS: dict[str, Callable] = {
    "TightBinding":       build_tight_binding,
    "HeisenbergXXX":      build_heisenberg_xxx,
    "XYModel":            build_xy_model,
    "XXZModel":           build_xxz_model,
    "TransverseIsing_h3": build_transverse_ising,
}


# ---------------------------------------------------------------------------
# PennyLane conversion + exact diagonalisation
# ---------------------------------------------------------------------------

def pauli_str_to_pl_op(pauli_str: str) -> qml.operation.Operator:
    ops = []
    for i, p in enumerate(pauli_str):
        if p == "X":
            ops.append(qml.PauliX(i))
        elif p == "Y":
            ops.append(qml.PauliY(i))
        elif p == "Z":
            ops.append(qml.PauliZ(i))
    if not ops:
        return qml.Identity(0)
    return qml.prod(*ops) if len(ops) > 1 else ops[0]


def build_pl_hamiltonian(
    n: int, term_list: list[tuple[str, float]]
) -> qml.Hamiltonian:
    coeffs, ops = [], []
    for p_str, coeff in term_list:
        ops.append(pauli_str_to_pl_op(p_str))
        coeffs.append(float(coeff))
    return qml.Hamiltonian(coeffs, ops)


def exact_ground_state_energy(term_list: list[tuple[str, float]], n: int) -> float:
    """Ground-state energy via exact diagonalization.

    Dense for small systems; sparse Lanczos (scipy eigsh) for n > 12, where a
    dense 2^n x 2^n matrix no longer fits in memory (16q dense ~ 68 GB).
    """
    H = build_pl_hamiltonian(n, term_list)
    if n <= 12:
        mat = qml.matrix(H, wire_order=range(n))
        return float(np.linalg.eigvalsh(mat)[0])

    # Large n: sparse smallest-algebraic eigenvalue.
    from scipy.sparse.linalg import eigsh
    sp = H.sparse_matrix(wire_order=range(n))
    vals = eigsh(sp, k=1, which="SA", return_eigenvectors=False)
    return float(vals[0])
