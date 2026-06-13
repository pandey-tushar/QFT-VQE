from __future__ import annotations

from functools import lru_cache

import numpy as np
import pennylane as qml
import scipy.linalg

from .ansatze import apply_ansatz
from .transforms import apply_fft_reference, apply_orbital_rotation, dst_i_matrix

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
    # Controls: QFT|0...0> = |+>^n exactly, so Hadamard-Before must reproduce
    # QFT-Only-Before; RandomEntangler asks whether ANY fixed entangler helps.
    "Hadamard-Before",
    "Hadamard-Sandwich",
    "RandomEntangler-Before",
    "RandomEntangler-Sandwich",
    # Fermionic Fourier transform (DST-I Givens network): the physically
    # correct momentum transform for the open-boundary free-fermion chains.
    "FFT-Sandwich",
    "FFT-Only-Before",
    "FFT-Only-After",
    # True matrix power QFT^alpha (dense unitary, <= 12 qubits).
    "TrueFracQFT-Sandwich-a05",
    "TrueFracQFT-Only-Before-a05",
    "TrueFracQFT-Only-After-a05",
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
    "Hadamard-Before":             "H on all wires -> Ansatz (control: same state as QFT-Only-Before)",
    "Hadamard-Sandwich":           "H layer -> Ansatz -> H layer (control)",
    "RandomEntangler-Before":      "Fixed random entangling layer -> Ansatz (control)",
    "RandomEntangler-Sandwich":    "Fixed random entangling layer -> Ansatz -> layer^dag (control)",
    "FFT-Sandwich":                "Fock reference + DST-I Givens network -> Ansatz -> network^dag",
    "FFT-Only-Before":             "Fock reference + DST-I Givens network -> Ansatz",
    "FFT-Only-After":              "Ansatz -> DST-I Givens network^dag",
    "TrueFracQFT-Sandwich-a05":    "QFT^0.5 (true matrix power) -> Ansatz -> QFT^-0.5",
    "TrueFracQFT-Only-Before-a05": "QFT^0.5 (true matrix power) -> Ansatz",
    "TrueFracQFT-Only-After-a05":  "Ansatz -> QFT^-0.5 (true matrix power)",
}


# -----------------------------------------------------------------------------
# Custom QFT variants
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
    """Forward gate-interpolated QFT^alpha (legacy gate sequence, unchanged).

    Scales every controlled-phase angle by alpha and replaces each Hadamard
    with H^alpha. NOTE: this is a heuristic interpolation between identity
    (alpha=0) and QFT (alpha=1); it is NOT the matrix power QFT^alpha (see
    the TrueFracQFT methods for that).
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

    Bug fixed here: the previous implementation negated the angles but kept
    the FORWARD gate order. H^alpha and the controlled phases acting on the
    same wire do not commute, so that was not the adjoint
    (max|F_inv F - I| ~ 0.33-0.45 for alpha=0.5, n=2-4). FracQFT-Sandwich /
    FracQFT-Only-After data produced before this fix used a mislabeled
    unitary; forward-only methods (FracQFT-Only-Before) were unaffected.
    """
    if inverse:
        qml.adjoint(_fractional_qft_forward)(wires, alpha)
    else:
        _fractional_qft_forward(wires, alpha)


# -----------------------------------------------------------------------------
# Controls and true fractional QFT
# -----------------------------------------------------------------------------

_ENTANGLER_SEED = 1234  # fixed control layer; one deterministic draw per n


def _random_entangler_layer(wires, seed: int = _ENTANGLER_SEED) -> None:
    """Fixed (seed-deterministic per n) entangling layer: {H, S} + CNOT brickwork.

    Control method: tests whether ANY fixed entangling layer reproduces an
    effect attributed to Fourier structure. The single-qubit gates are drawn
    once per (seed, n) via default_rng([seed, n]) — every circuit evaluation
    sees the same layer. Two-qubit part: CNOTs on (0,1),(2,3),... then
    (1,2),(3,4),...
    """
    wires = list(wires)
    n = len(wires)
    rng = np.random.default_rng([seed, n])
    for w in wires:
        if rng.integers(2) == 0:
            qml.Hadamard(wires=w)
        else:
            qml.S(wires=w)
    for i in range(0, n - 1, 2):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    for i in range(1, n - 1, 2):
        qml.CNOT(wires=[wires[i], wires[i + 1]])


@lru_cache(maxsize=None)
def _true_fractional_qft_matrix(n_qubits: int, alpha: float) -> np.ndarray:
    """True principal matrix power QFT^alpha as a dense 2^n x 2^n unitary.

    The qml.QFT matrix F is unitary (normal), so its complex Schur form
    F = Q T Q^dag has diagonal T; with theta_k = Arg(T_kk) (the DFT spectrum
    is {1, -1, i, -i}),

        F^alpha = Q diag(e^{i alpha theta_k}) Q^dag.

    This is the honest "fractional QFT" the gate-interpolated fractional_qft
    is compared against: F^1 = F, F^0 = I, F^a F^b = F^{a+b} exactly.

    Raises
    ------
    ValueError for n_qubits > 12: the dense unitary grows as 4^n (already
    ~268 MB at 13 qubits) — exclude TrueFracQFT-* methods from configs with
    chain sizes above 12.
    """
    if n_qubits > 12:
        raise ValueError(
            f"TrueFracQFT methods require a dense 2^{n_qubits} x 2^{n_qubits} "
            "unitary and are supported only for n_qubits <= 12; remove "
            "TrueFracQFT-* methods from configs at larger chain sizes."
        )
    F = qml.matrix(qml.QFT(wires=range(n_qubits)))
    # scipy.linalg.schur returns (T, Z) with F = Z T Z^dag, T diagonal here.
    T, Z = scipy.linalg.schur(F, output="complex")
    return (Z * np.exp(1j * alpha * np.angle(np.diag(T)))) @ Z.conj().T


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
    model: str | None = None,
    diff_method: str | None = None,
    shots: int | None = None,
    device_seed: int | None = None,
) -> qml.QNode:
    """Build the energy QNode for one (method, ansatz) combination.

    Circuit order: |0...0> -> [method pre-layer] -> ansatz -> [method
    post-layer] -> expval(H). `model` is only required by the HVA ansatz
    (per-model layer structure and reference state); other ansaetze ignore it.

    `diff_method=None` (default) gives the plain numpy-interface QNode for
    the gradient-free optimizers; "adjoint" switches to the autograd
    interface so qml.grad can drive lightning's adjoint differentiation
    (L_BFGS_B). Forward evaluation accepts plain numpy arrays either way.

    `shots` enables finite-shot (NISQ) optimization; `device_seed` makes the
    shot noise reproducible per run. Adjoint differentiation needs exact
    expectation values, so callers must not pair ``diff_method="adjoint"`` with
    finite ``shots`` (the runner gates this — L_BFGS_B drops adjoint under shots).
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method: {method!r}. Choose from {SUPPORTED_METHODS}")

    # Finite shots are applied to the QNode via qml.set_shots (below), not the
    # device — setting shots on the device is deprecated in PennyLane 0.45+.
    # `device_seed` (used only when sampling) makes the shot noise reproducible.
    if shots is not None:
        dev = qml.device(device_name, wires=n_qubits, seed=device_seed)
    else:
        dev = qml.device(device_name, wires=n_qubits)

    # Built once per QNode (not per evaluation)
    frac_matrix = (
        _true_fractional_qft_matrix(n_qubits, 0.5)
        if method.startswith("TrueFracQFT")
        else None
    )
    dst_W = dst_i_matrix(n_qubits) if method.startswith("FFT") else None

    def circuit(params):
        wires = range(n_qubits)
        if method == "QFT-Sandwich":
            qml.QFT(wires=wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.adjoint(qml.QFT)(wires=wires)
        elif method == "QFT-Only-Before":
            qml.QFT(wires=wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "QFT-Only-After":
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.adjoint(qml.QFT)(wires=wires)
        elif method == "AQFT2-Sandwich":
            aqft(wires, k_max=2, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            aqft(wires, k_max=2, inverse=True)
        elif method == "AQFT3-Sandwich":
            aqft(wires, k_max=3, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            aqft(wires, k_max=3, inverse=True)
        elif method == "AQFT2-Only-Before":
            aqft(wires, k_max=2, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "AQFT2-Only-After":
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            aqft(wires, k_max=2, inverse=True)
        elif method == "FracQFT-Sandwich-a05":
            fractional_qft(wires, alpha=0.5, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            fractional_qft(wires, alpha=0.5, inverse=True)
        elif method == "FracQFT-Only-Before-a05":
            fractional_qft(wires, alpha=0.5, inverse=False)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "FracQFT-Only-After-a05":
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            fractional_qft(wires, alpha=0.5, inverse=True)
        elif method == "Hadamard-Before":
            for w in wires:
                qml.Hadamard(wires=w)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "Hadamard-Sandwich":
            for w in wires:
                qml.Hadamard(wires=w)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            for w in wires:
                qml.Hadamard(wires=w)
        elif method == "RandomEntangler-Before":
            _random_entangler_layer(wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "RandomEntangler-Sandwich":
            _random_entangler_layer(wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.adjoint(_random_entangler_layer)(wires)
        elif method == "FFT-Sandwich":
            apply_fft_reference(wires)
            apply_orbital_rotation(wires, dst_W)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.adjoint(apply_orbital_rotation)(wires, dst_W)
        elif method == "FFT-Only-Before":
            apply_fft_reference(wires)
            apply_orbital_rotation(wires, dst_W)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "FFT-Only-After":
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.adjoint(apply_orbital_rotation)(wires, dst_W)
        elif method == "TrueFracQFT-Sandwich-a05":
            qml.QubitUnitary(frac_matrix, wires=wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.QubitUnitary(frac_matrix.conj().T, wires=wires)
        elif method == "TrueFracQFT-Only-Before-a05":
            qml.QubitUnitary(frac_matrix, wires=wires)
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        elif method == "TrueFracQFT-Only-After-a05":
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
            qml.QubitUnitary(frac_matrix.conj().T, wires=wires)
        else:  # Standard
            apply_ansatz(params, n_qubits, reps, ansatz_name, model=model)
        return qml.expval(hamiltonian)

    if diff_method is None:
        qnode = qml.QNode(circuit, dev, interface="numpy")
    else:
        qnode = qml.QNode(circuit, dev, interface="autograd", diff_method=diff_method)
    if shots is not None:
        qnode = qml.set_shots(qnode, shots=shots)
    return qnode
