from __future__ import annotations

import math
import numpy as np
import pennylane as qml
from .ansatze import apply_ansatz

SUPPORTED_METHODS: list[str] = [
    "Standard",
    "QFT-Sandwich",
    "QFT-Only-Before",
    "QFT-Only-After",
    # AQFT variants (Coppersmith truncation: drop controlled-phase R_k for k > k_max)
    "AQFT2-Sandwich",
    "AQFT3-Sandwich",
    "AQFT2-Only-Before",
    "AQFT2-Only-After",
    # Fractional QFT^alpha (phase-interpolation method)
    "FracQFT-Sandwich-a05",
    "FracQFT-Only-Before-a05",
    "FracQFT-Only-After-a05",
    # Fermionic FFT (exact free-fermion basis rotation via Givens network)
    "FFFT-Sandwich",
    # Hamiltonian-rotated QFT: the meaningful "before" — the QFT acts on the
    # Hamiltonian (QFT^dag H QFT), NOT on the trivial |0> state.
    "QFT-HRotated",
]

METHOD_DESCRIPTIONS: dict[str, str] = {
    "Standard":                "Ansatz only (no QFT)",
    "QFT-Sandwich":            "QFT -> Ansatz -> QFT^dag",
    "QFT-Only-Before":         "QFT -> Ansatz",
    "QFT-Only-After":          "Ansatz -> QFT^dag",
    "AQFT2-Sandwich":          "AQFT(k_max=2) -> Ansatz -> AQFT(k_max=2)^dag",
    "AQFT3-Sandwich":          "AQFT(k_max=3) -> Ansatz -> AQFT(k_max=3)^dag",
    "AQFT2-Only-Before":       "AQFT(k_max=2) -> Ansatz",
    "AQFT2-Only-After":        "Ansatz -> AQFT(k_max=2)^dag",
    "FracQFT-Sandwich-a05":    "QFT^0.5 -> Ansatz -> QFT^-0.5",
    "FracQFT-Only-Before-a05": "QFT^0.5 -> Ansatz",
    "FracQFT-Only-After-a05":  "Ansatz -> QFT^-0.5",
    "FFFT-Sandwich":           "FFFT -> Ansatz -> FFFT^dag (free-fermion momentum basis)",
    "QFT-HRotated":            "Ansatz -> QFT  (optimize QFT^dag H QFT; meaningful 'before')",
}


# -----------------------------------------------------------------------------
# Custom QFT variants (ported from qft_vqe_bench, Oussama)
# -----------------------------------------------------------------------------

def _swap_layer(wires) -> None:
    n = len(wires)
    for i in range(n // 2):
        qml.SWAP(wires=[wires[i], wires[n - 1 - i]])


def _aqft_unswapped(wires, k_max: int) -> None:
    """Approximate QFT — drops controlled-phase rotations with k = j-i+1 > k_max."""
    n = len(wires)
    for i in range(n):
        qml.Hadamard(wires=wires[i])
        for j in range(i + 1, n):
            k = j - i + 1
            if k > k_max:
                continue
            angle = np.pi / (2 ** (j - i))
            qml.ControlledPhaseShift(angle, wires=[wires[j], wires[i]])


def aqft(wires, k_max: int, inverse: bool = False) -> None:
    wires = list(wires)
    if inverse:
        _swap_layer(wires)
        qml.adjoint(_aqft_unswapped)(wires, k_max=k_max)
    else:
        _aqft_unswapped(wires, k_max=k_max)
        _swap_layer(wires)


def _dft_matrix(n: int) -> np.ndarray:
    """Unitary discrete Fourier transform matrix (n x n)."""
    j, k = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.exp(2j * np.pi * j * k / n) / np.sqrt(n)


def ffft(wires, inverse: bool = False) -> None:
    """Fermionic Fast Fourier Transform.

    Maps fermionic modes from position to momentum space. Implemented as the
    single-particle (Gaussian) basis rotation defined by the DFT matrix, applied
    via PennyLane's Givens-network decomposition (qml.BasisRotation). Exact and
    O(n^2) gates. For free-fermion Hamiltonians (TightBinding, Kitaev) this is the
    transform that diagonalizes the quadratic form.

    Note: the fermionic vacuum |0...0> is invariant under FFFT, so an FFFT applied
    *before* the ansatz on |0> is the identity. The FFFT only does work after the
    ansatz (hence FFFT-Sandwich == FFFT-after).
    """
    wires = list(wires)
    F = _dft_matrix(len(wires))
    U = F.conj().T if inverse else F
    qml.BasisRotation(wires=wires, unitary_matrix=U)


def _h_alpha_matrix(alpha: float) -> np.ndarray:
    """Fractional power of the Hadamard gate, exactly unitary for all alpha.

    H is Hermitian AND unitary, so its eigenvalues are +-1 with projectors
    P+- = (I +- H)/2, and the principal matrix power is

        H^alpha = P+ + e^{i pi alpha} P-
                = [ (1 + e^{i pi alpha}) I + (1 - e^{i pi alpha}) H ] / 2.

    Endpoints H^0 = I and H^1 = H; group property H^a H^b = H^{a+b} holds
    exactly (shared eigenbasis), so no SVD reprojection is needed.
    """
    H = (1.0 / np.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=complex)
    if abs(alpha - 1.0) < 1e-12:
        return H
    if abs(alpha) < 1e-12:
        return np.eye(2, dtype=complex)
    phase = np.exp(1j * np.pi * alpha)
    return 0.5 * ((1.0 + phase) * np.eye(2, dtype=complex) + (1.0 - phase) * H)


def _fractional_qft_forward(wires, alpha: float) -> None:
    """Forward gate-interpolated QFT^alpha.

    Scales every controlled-phase angle by alpha and replaces each Hadamard
    with H^alpha. NOTE: this is a heuristic interpolation between identity
    (alpha=0) and QFT (alpha=1); it is NOT the matrix power QFT^alpha.
    """
    wires = list(wires)
    n = len(wires)
    a = alpha
    for i in range(n):
        if abs(a) > 1e-12:
            if abs(a - 1.0) < 1e-12:
                qml.Hadamard(wires=wires[i])
            elif abs(a + 1.0) < 1e-12:
                qml.Hadamard(wires=wires[i])  # H is self-adjoint
            else:
                qml.QubitUnitary(_h_alpha_matrix(a), wires=wires[i])
        for j in range(i + 1, n):
            angle = a * np.pi / (2 ** (j - i))
            if abs(angle) > 1e-12:
                qml.ControlledPhaseShift(angle, wires=[wires[j], wires[i]])
    if abs(a) > 0.05:
        _swap_layer(wires)


def fractional_qft(wires, alpha: float, inverse: bool = False) -> None:
    """Gate-interpolated QFT^alpha (forward) or its exact adjoint (inverse).

    inverse=True applies qml.adjoint of the forward sequence — reversed gate
    order with inverted gates — so inverse(forward(|psi>)) = |psi> exactly.

    Bug fixed here (ported from the integration branch): the previous
    implementation negated the angles but kept the FORWARD gate order.
    H^alpha and the controlled phases acting on the same wire do not commute,
    so that was not the adjoint (max|F_inv F - I| ~ 0.33-0.45 for alpha=0.5,
    n=2-4). FracQFT-Sandwich / FracQFT-Only-After data produced before this
    fix used a mislabeled unitary; forward-only methods (FracQFT-Only-Before)
    were unaffected.
    """
    if inverse:
        qml.adjoint(_fractional_qft_forward)(wires, alpha)
    else:
        _fractional_qft_forward(wires, alpha)


# -----------------------------------------------------------------------------
# QNode builder
# -----------------------------------------------------------------------------

def build_qnode(
    n_qubits: int,
    hamiltonian: qml.Hamiltonian,
    method: str,
    ansatz_name: str,
    reps: int,
    device_name: str = "default.qubit",
    shots: int | None = None,
    device_seed: int | None = None,
) -> qml.QNode:
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method: {method!r}. Choose from {SUPPORTED_METHODS}")

    if shots is not None and device_seed is not None:
        dev = qml.device(device_name, wires=n_qubits, shots=shots, seed=device_seed)
    else:
        dev = qml.device(device_name, wires=n_qubits, shots=shots)

    @qml.qnode(dev, interface="numpy")
    def circuit(params):
        wires = range(n_qubits)
        if method == "QFT-Sandwich":
            qml.QFT(wires=wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            qml.adjoint(qml.QFT)(wires=wires)
        elif method == "QFT-Only-Before":
            qml.QFT(wires=wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
        elif method == "QFT-Only-After":
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            qml.adjoint(qml.QFT)(wires=wires)
        elif method == "AQFT2-Sandwich":
            aqft(wires, k_max=2, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            aqft(wires, k_max=2, inverse=True)
        elif method == "AQFT3-Sandwich":
            aqft(wires, k_max=3, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            aqft(wires, k_max=3, inverse=True)
        elif method == "AQFT2-Only-Before":
            aqft(wires, k_max=2, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
        elif method == "AQFT2-Only-After":
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            aqft(wires, k_max=2, inverse=True)
        elif method == "FracQFT-Sandwich-a05":
            fractional_qft(wires, alpha=0.5, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            fractional_qft(wires, alpha=0.5, inverse=True)
        elif method == "FracQFT-Only-Before-a05":
            fractional_qft(wires, alpha=0.5, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
        elif method == "FracQFT-Only-After-a05":
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            fractional_qft(wires, alpha=0.5, inverse=True)
        elif method == "FFFT-Sandwich":
            ffft(wires, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            ffft(wires, inverse=True)
        elif method == "QFT-HRotated":
            # Optimize against the Fourier-rotated Hamiltonian QFT^dag H QFT:
            # apply the ansatz, then a forward QFT, then measure H. Same spectrum
            # as H, different (momentum-basis) optimization landscape.
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            qml.QFT(wires=wires)
        else:  # Standard
            apply_ansatz(params, n_qubits, reps, ansatz_name)
        return qml.expval(hamiltonian)

    return circuit
