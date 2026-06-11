"""Shared fixtures and independent reference implementations for the test suite.

The helpers here deliberately avoid the code paths under test:

* ``term_list_to_dense`` builds Hamiltonian matrices with raw ``np.kron``
  (independent of ``qml.matrix``), so exact-energy tests cross-validate two
  unrelated code paths.
* ``dft_matrix`` is the textbook DFT, ``F_jk = omega^{jk} / sqrt(N)``, used to
  pin the wire/ordering conventions of every Fourier-type circuit.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

# Single-qubit Pauli matrices (exact integer/complex entries).
PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def pauli_string_to_matrix(pauli_str: str) -> np.ndarray:
    """Kron product of single-qubit Paulis; leftmost character acts on wire 0 (MSB)."""
    mat = np.array([[1.0 + 0j]])
    for ch in pauli_str:
        mat = np.kron(mat, PAULI[ch])
    return mat


def term_list_to_dense(term_list: list[tuple[str, float]]) -> np.ndarray:
    """Dense Hamiltonian from a (pauli_string, coeff) term list — independent of PennyLane."""
    n = len(term_list[0][0])
    H = np.zeros((2**n, 2**n), dtype=complex)
    for p_str, coeff in term_list:
        H += coeff * pauli_string_to_matrix(p_str)
    return H


def dft_matrix(n_qubits: int) -> np.ndarray:
    """Textbook DFT matrix on N = 2**n_qubits points: F_jk = omega^{jk}/sqrt(N)."""
    dim = 2**n_qubits
    omega = np.exp(2j * np.pi / dim)
    j, k = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
    return omega ** (j * k) / np.sqrt(dim)


def qfunc_matrix(qfunc, n_qubits: int, *args, **kwargs) -> np.ndarray:
    """Unitary matrix of a gate-sequence function, wire 0 = most significant bit."""
    return qml.matrix(qfunc, wire_order=range(n_qubits))(*args, **kwargs)


def assert_unitary(U: np.ndarray, atol: float = 1e-10) -> None:
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=atol)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
