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


def build_kitaev_chain(
    n: int, mu: float = 1.0, t: float = 1.0, delta: float = 1.0, **_
) -> list[tuple[str, float]]:
    """Kitaev p-wave chain with open boundaries, after Jordan-Wigner.

    Fermionic model (Kitaev, Phys.-Usp. 44, 131 (2001)):

        H = sum_j [ -t (c+_j c_{j+1} + h.c.) + delta (c_j c_{j+1} + h.c.) ]
            - mu sum_j (n_j - 1/2)

    Jordan-Wigner with n_j = (1 - Z_j)/2; strings cancel on nearest-neighbour
    bonds of an open chain (periodic wrapping would pick up the parity string,
    so this builder is open-BC only):

        hopping   ->  -(t/2)     (X_j X_{j+1} + Y_j Y_{j+1})
        pairing   ->  -(delta/2) (X_j X_{j+1} - Y_j Y_{j+1})
        chem. pot ->  +(mu/2) Z_j          [mu/2, not mu: n - 1/2 = -Z/2]

    Topological for |mu| < 2t (delta != 0). There the ground state is a parity
    doublet split exponentially in n (Majorana edge pair) — the physical gap
    is E2 - E0, and energy-error benchmarks tighter than the E1 - E0 splitting
    are ambiguous between the two parity sectors.
    """
    terms = []
    for i in range(n - 1):
        xx = list("I" * n); xx[i] = "X"; xx[i + 1] = "X"
        yy = list("I" * n); yy[i] = "Y"; yy[i + 1] = "Y"
        terms.append(("".join(xx), -0.5 * (t + delta)))
        terms.append(("".join(yy), -0.5 * (t - delta)))
    for i in range(n):
        z = list("I" * n); z[i] = "Z"
        terms.append(("".join(z), 0.5 * mu))
    return terms


HAMILTONIAN_BUILDERS: dict[str, Callable] = {
    "TightBinding":       build_tight_binding,
    "HeisenbergXXX":      build_heisenberg_xxx,
    "XYModel":            build_xy_model,
    "XXZModel":           build_xxz_model,
    "TransverseIsing_h3": build_transverse_ising,
    "KitaevChain":        build_kitaev_chain,
}


# ---------------------------------------------------------------------------
# PennyLane conversion + exact diagonalisation
# ---------------------------------------------------------------------------

# Drop numerically-zero Pauli terms (e.g. Kitaev YY at t = delta, Z at mu = 0):
# each costs a per-term device expectation yet contributes exactly 0.0 to <H>,
# so dropping is exact (bit-identical energies) and purely saves time.
_ZERO_COEFF_ATOL = 1e-15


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
        if abs(coeff) < _ZERO_COEFF_ATOL:
            continue
        ops.append(pauli_str_to_pl_op(p_str))
        coeffs.append(float(coeff))
    if not ops:
        raise ValueError(
            f"All {len(term_list)} Hamiltonian terms have zero coefficient "
            "(|c| < 1e-15) — check the model parameters."
        )
    return qml.Hamiltonian(coeffs, ops)


def term_list_to_sparse(term_list: list[tuple[str, float]], n: int):
    """Build the Hamiltonian as a scipy.sparse CSR matrix.

    Each Pauli string contributes a Kronecker product of 2x2 sparse factors
    (exactly 2^n nonzeros per term), so the full matrix holds about
    n_terms * 2^n nonzeros — at 20 qubits with ~60 terms that is ~1 GB
    transiently, which is HPC-node territory; do not build 18-20q matrices
    on a laptop. Wire order matches qml.matrix(H, wire_order=range(n)):
    string position i = wire i, leftmost = most significant.
    """
    import scipy.sparse as sp

    paulis = {
        "I": sp.identity(2, format="csr", dtype=complex),
        "X": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex)),
        "Y": sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex)),
        "Z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex)),
    }
    dim = 2**n
    H_sp = sp.csr_matrix((dim, dim), dtype=complex)
    for p_str, coeff in term_list:
        if abs(coeff) < _ZERO_COEFF_ATOL:
            continue
        op = sp.identity(1, format="csr", dtype=complex)
        for ch in p_str:
            op = sp.kron(op, paulis[ch], format="csr")
        H_sp = H_sp + coeff * op
    return H_sp.tocsr()


def exact_ground_state_energy(
    term_list: list[tuple[str, float]], n: int, sparse_threshold: int = 12
) -> float:
    """Exact ground-state energy via dense or sparse diagonalization.

    Dense ``eigvalsh`` up to ``sparse_threshold`` qubits (the dense matrix
    needs 16 * 4^n bytes — 68 GB at 16q, impossible); above that, sparse
    Lanczos (``scipy.sparse.linalg.eigsh``, k=4, smallest-algebraic) — the
    path used for the 14-20 qubit campaign sizes. The Pauli-sum matrix is
    Hermitian by construction (real coefficients); eigsh raises
    ArpackNoConvergence on failure rather than returning a wrong number.
    """
    if n <= sparse_threshold:
        H = build_pl_hamiltonian(n, term_list)
        mat = qml.matrix(H, wire_order=range(n))
        return float(np.linalg.eigvalsh(mat)[0])

    from scipy.sparse.linalg import eigsh

    H_sp = term_list_to_sparse(term_list, n)
    evals = eigsh(H_sp, k=4, which="SA", tol=1e-10, return_eigenvectors=False)
    return float(np.min(evals))
