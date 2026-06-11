"""1D lattice Hamiltonians as Pauli term lists, plus exact-diagonalization helpers.

Conventions (all builders):
    * Open boundary conditions (nearest-neighbour bonds i, i+1 for i < n-1).
    * Wire 0 is the leftmost site; a term list entry is (pauli_string, coeff)
      with the string indexed by site.
    * hbar = 1; couplings are dimensionless (energies in units of |J| or |t|).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pennylane as qml

# ---------------------------------------------------------------------------
# Term-list builders  (each returns list of (pauli_string, coefficient))
# ---------------------------------------------------------------------------

def _bonds(n: int, boundary: str) -> list[tuple[int, int]]:
    """Nearest-neighbour bonds; PBC adds the (n-1, 0) wraparound bond.

    PBC is defined at the SPIN level (a wraparound Pauli bond), which makes
    the Hamiltonian exactly translation-invariant — note that under
    Jordan-Wigner this is NOT globally equivalent to periodic fermions (the
    boundary hopping picks up a fermion-parity sign; see
    tests/test_hamiltonians_pbc.py). For n = 2 the wraparound would duplicate
    the (0, 1) bond, so it is skipped.
    """
    if boundary not in ("obc", "pbc"):
        raise ValueError(f"Unknown boundary {boundary!r} (expected 'obc' or 'pbc')")
    bonds = [(i, i + 1) for i in range(n - 1)]
    if boundary == "pbc" and n > 2:
        bonds.append((n - 1, 0))
    return bonds


def _two_site_term(n: int, a: int, b: int, pauli: str) -> str:
    op = list("I" * n)
    op[a] = pauli
    op[b] = pauli
    return "".join(op)


def build_tight_binding(
    n: int, t: float = 1.0, boundary: str = "obc", **_
) -> list[tuple[str, float]]:
    """Spinless free fermions, H = -t sum_i (c^dag_i c_{i+1} + h.c.), via Jordan-Wigner.

    Derivation: with c_i = (prod_{l<i} Z_l) sigma^-_i one has, for adjacent sites,
    (X_i X_{i+1} + Y_i Y_{i+1})/2 = c^dag_i c_{i+1} + c^dag_{i+1} c_i, so the
    spin representation is  H = -(t/2) sum_i (X_i X_{i+1} + Y_i Y_{i+1}).
    OBC single-particle spectrum: eps_k = -2t cos(k pi/(n+1)), k = 1..n;
    ground state fills all eps_k < 0 (validated in tests/test_hamiltonians.py).
    With boundary="pbc" the wraparound SPIN bond is added (JW parity sectors —
    see tests/test_hamiltonians_pbc.py for the sector-resolved solution).
    """
    terms = []
    for a, b in _bonds(n, boundary):
        terms.append((_two_site_term(n, a, b, "X"), -0.5 * t))
        terms.append((_two_site_term(n, a, b, "Y"), -0.5 * t))
    return terms


def build_heisenberg_xxx(
    n: int, J: float = 1.0, boundary: str = "obc", **_
) -> list[tuple[str, float]]:
    """Isotropic Heisenberg chain, H = J sum_i S_i . S_{i+1} (Pauli normalization).

    J > 0 is ANTIFERROMAGNETIC in this convention: the two-site spectrum is
    {-3J (singlet), +J (triplet)} — pinned in tests. The ground state of the
    even-n chain lies in the total-S_z = 0 sector (Lieb-Mattis).
    """
    terms = []
    for a, b in _bonds(n, boundary):
        for pauli in "XYZ":
            terms.append((_two_site_term(n, a, b, pauli), J))
    return terms


def build_xy_model(
    n: int, J: float = 1.0, boundary: str = "obc", **_
) -> list[tuple[str, float]]:
    """Isotropic XY chain, H = J sum_i (X_i X_{i+1} + Y_i Y_{i+1}).

    Jordan-Wigner maps this to free fermions with hopping amplitude +2J
    (cf. build_tight_binding with t -> -2J); the spectrum is identical to the
    tight-binding chain up to the sign of the hopping, which is irrelevant for
    the OBC ground energy (bipartite lattice).
    """
    terms = []
    for a, b in _bonds(n, boundary):
        for pauli in "XY":
            terms.append((_two_site_term(n, a, b, pauli), J))
    return terms


def build_xxz_model(
    n: int, Jxy: float = 1.0, Jz: float = 0.5, boundary: str = "obc", **_
) -> list[tuple[str, float]]:
    """XXZ chain, H = sum_i [Jxy (X_i X_{i+1} + Y_i Y_{i+1}) + Jz Z_i Z_{i+1}].

    Anisotropy Delta = Jz/Jxy; the default Delta = 0.5 lies in the gapless
    planar (XY) phase -1 < Delta <= 1. Two-site ground state is the singlet
    combination with E = -Jz - 2 Jxy (pinned in tests).
    """
    terms = []
    for a, b in _bonds(n, boundary):
        for pauli in "XY":
            terms.append((_two_site_term(n, a, b, pauli), Jxy))
        terms.append((_two_site_term(n, a, b, "Z"), Jz))
    return terms


def build_transverse_ising(
    n: int, J: float = 1.0, h: float = 3.0, boundary: str = "obc", **_
) -> list[tuple[str, float]]:
    """Transverse-field Ising chain, H = -J sum_i Z_i Z_{i+1} - h sum_i X_i.

    J > 0 is FERROMAGNETIC (aligned spins minimize -J Z Z). Quantum critical
    point at h/J = 1 (thermodynamic limit); h/J = 3 is deep in the paramagnetic
    phase where the ground state is close to the product |+>^n. Free-fermion
    solution (Lieb-Schultz-Mattis, OBC): E_GS = -(1/2) sum_k Lambda_k with
    Lambda_k the singular values of 2h*I - 2J*L (L = lower shift) — validated
    in tests.
    """
    terms = []
    for a, b in _bonds(n, boundary):
        terms.append((_two_site_term(n, a, b, "Z"), -J))
    for i in range(n):
        x = list("I" * n); x[i] = "X"
        terms.append(("".join(x), -h))
    return terms


HAMILTONIAN_BUILDERS: dict[str, Callable] = {
    "TightBinding":       build_tight_binding,
    "HeisenbergXXX":      build_heisenberg_xxx,
    "XYModel":            build_xy_model,
    "XXZModel":           build_xxz_model,
    "TransverseIsing":    build_transverse_ising,
    # Deprecated alias (h is a real parameter, not part of the model name);
    # kept so existing configs and results CSVs resolve unchanged.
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


@dataclass(frozen=True)
class GroundStateResult:
    """Exact ground-state data for metric computation.

    Attributes: energy E0; gap E1 - E0; normalized ground eigenvector
    (statevector ordering: wire 0 = most significant bit); degeneracy = number
    of eigenvalues within `degeneracy_tol` of E0.
    """

    energy: float
    gap: float
    vector: np.ndarray
    degeneracy: int


def _lowest_eigenvalues(term_list: list[tuple[str, float]], n: int) -> np.ndarray:
    """Dense spectrum of the Hamiltonian (eigvalsh — Hermitian solver only)."""
    H = build_pl_hamiltonian(n, term_list)
    mat = qml.matrix(H, wire_order=range(n))
    return np.linalg.eigvalsh(mat)


def term_list_to_sparse(term_list: list[tuple[str, float]], n: int):
    """Sparse CSR Hamiltonian built by Pauli kron products (no PennyLane).

    Memory: ~O(#terms * 2^n) nonzeros — at n = 16 with ~50 terms this is a few
    hundred MB transiently, vs the impossible 68 GB dense matrix.
    """
    import scipy.sparse as sp

    paulis = {
        "I": sp.identity(2, format="csr", dtype=complex),
        "X": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex)),
        "Y": sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex)),
        "Z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex)),
    }
    dim = 2**n
    H = sp.csr_matrix((dim, dim), dtype=complex)
    for p_str, coeff in term_list:
        term = paulis[p_str[0]].copy()
        for ch in p_str[1:]:
            term = sp.kron(term, paulis[ch], format="csr")
        H = H + coeff * term
    return H


def exact_ground_state(
    term_list: list[tuple[str, float]],
    n: int,
    degeneracy_tol: float = 1e-9,
    sparse_threshold: int = 12,
) -> GroundStateResult:
    """Ground energy, gap, eigenvector, and degeneracy in one diagonalization.

    Dense ``eigh`` up to ``sparse_threshold`` qubits; above that, sparse
    Lanczos (``scipy.sparse.linalg.eigsh``, k=4, smallest-algebraic) — the
    14-16 qubit path (Decision 4). k=4 so near-degeneracies are still
    detectable through ``degeneracy_tol``.
    """
    if n <= sparse_threshold:
        H = build_pl_hamiltonian(n, term_list)
        mat = qml.matrix(H, wire_order=range(n))
        evals, evecs = np.linalg.eigh(mat)
        low_evals = evals[:4]
        vector = np.asarray(evecs[:, 0], dtype=complex)
    else:
        from scipy.sparse.linalg import eigsh

        H_sp = term_list_to_sparse(term_list, n)
        evals_k, evecs_k = eigsh(H_sp, k=4, which="SA", tol=1e-10)
        order = np.argsort(evals_k)
        low_evals = evals_k[order]
        vector = np.asarray(evecs_k[:, order[0]], dtype=complex)
        vector = vector / np.linalg.norm(vector)

    degeneracy = int(np.sum(low_evals - low_evals[0] < degeneracy_tol))
    return GroundStateResult(
        energy=float(low_evals[0]),
        gap=float(low_evals[1] - low_evals[0]),
        vector=vector,
        degeneracy=degeneracy,
    )


def exact_ground_state_energy(term_list: list[tuple[str, float]], n: int) -> float:
    """Exact ground-state energy by dense diagonalization (viable for n <= 12)."""
    return float(_lowest_eigenvalues(term_list, n)[0])


def exact_ground_state_summary(term_list: list[tuple[str, float]], n: int) -> tuple[float, float]:
    """Ground energy E0 and spectral gap E1 - E0 from a single diagonalization."""
    evals = _lowest_eigenvalues(term_list, n)
    return float(evals[0]), float(evals[1] - evals[0])


def exact_spectral_gap(term_list: list[tuple[str, float]], n: int) -> float:
    """Spectral gap E1 - E0 (0 for a degenerate ground state)."""
    return exact_ground_state_summary(term_list, n)[1]


def assert_nondegenerate_gs(
    term_list: list[tuple[str, float]], n: int, tol: float = 1e-9
) -> float:
    """Fail loudly if the ground state is (numerically) degenerate.

    Energy-error and fidelity metrics are ill-defined against a degenerate
    ground space (e.g. TightBinding with odd n has a single-particle zero mode
    at k = (n+1)/2, giving a 2-fold many-body ground state).

    Returns the gap when non-degenerate; raises ``ValueError`` otherwise.
    """
    gap = exact_spectral_gap(term_list, n)
    if gap < tol:
        raise ValueError(
            f"Degenerate ground state: gap = {gap:.3e} < tol = {tol:.1e} "
            f"for n = {n}. Pick a different chain size/parameters, or extend "
            f"the metrics to project onto the ground space."
        )
    return gap
