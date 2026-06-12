from __future__ import annotations

import numpy as np
import pennylane as qml

SUPPORTED_ANSATZE: list[str] = [
    "EfficientSU2_linear",
    "EfficientSU2_circular",
    "RealAmplitudes",
    "HVA",
]


def count_params(ansatz_name: str, n_qubits: int, reps: int) -> int:
    if "EfficientSU2" in ansatz_name:
        return 2 * n_qubits * (reps + 1)
    if "RealAmplitudes" in ansatz_name:
        return n_qubits * (reps + 1)
    if "HVA" in ansatz_name:
        # initial RY layer (n) + per rep: field RX (1) + IsingZZ/XX/YY angles (3)
        return n_qubits + 4 * reps
    raise ValueError(f"Unknown ansatz: {ansatz_name!r}. Choose from {SUPPORTED_ANSATZE}")


def apply_ansatz(
    params: np.ndarray, n_qubits: int, reps: int, ansatz_name: str
) -> None:
    """Apply ansatz gates in-place inside an open QNode context."""
    idx = 0
    circular = "circular" in ansatz_name

    if "EfficientSU2" in ansatz_name:
        for _ in range(reps):
            for i in range(n_qubits):
                qml.RY(params[idx], wires=i); idx += 1
            for i in range(n_qubits):
                qml.RZ(params[idx], wires=i); idx += 1
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            if circular and n_qubits > 1:
                qml.CNOT(wires=[n_qubits - 1, 0])
        # Final rotation layer
        for i in range(n_qubits):
            qml.RY(params[idx], wires=i); idx += 1
        for i in range(n_qubits):
            qml.RZ(params[idx], wires=i); idx += 1

    elif "RealAmplitudes" in ansatz_name:
        for _ in range(reps):
            for i in range(n_qubits):
                qml.RY(params[idx], wires=i); idx += 1
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            if circular and n_qubits > 1:
                qml.CNOT(wires=[n_qubits - 1, 0])
        # Final rotation layer
        for i in range(n_qubits):
            qml.RY(params[idx], wires=i); idx += 1

    elif "HVA" in ansatz_name:
        # Hamiltonian Variational Ansatz for 1D nearest-neighbor spin chains.
        # Per rep: a transverse-field RX layer + parameterized IsingZZ/XX/YY
        # rotations on even-then-odd bonds (one shared angle per term group, the
        # HVA hallmark). An initial RY layer is added for trainability under the
        # random-init framework (true HVA warm-starts near the adiabatic path).
        even = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
        odd = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
        bonds = even + odd

        for i in range(n_qubits):
            qml.RY(params[idx], wires=i); idx += 1

        for _ in range(reps):
            t_x = params[idx]; idx += 1
            for i in range(n_qubits):
                qml.RX(t_x, wires=i)
            t_zz = params[idx]; idx += 1
            for a, b in bonds:
                qml.IsingZZ(t_zz, wires=[a, b])
            t_xx = params[idx]; idx += 1
            for a, b in bonds:
                qml.IsingXX(t_xx, wires=[a, b])
            t_yy = params[idx]; idx += 1
            for a, b in bonds:
                qml.IsingYY(t_yy, wires=[a, b])

    else:
        raise ValueError(f"Unknown ansatz: {ansatz_name!r}")
