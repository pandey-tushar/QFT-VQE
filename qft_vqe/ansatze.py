from __future__ import annotations

import numpy as np
import pennylane as qml

SUPPORTED_ANSATZE: list[str] = [
    "EfficientSU2_linear",
    "EfficientSU2_circular",
    "RealAmplitudes",
]


def count_params(ansatz_name: str, n_qubits: int, reps: int) -> int:
    if "EfficientSU2" in ansatz_name:
        return 2 * n_qubits * (reps + 1)
    if "RealAmplitudes" in ansatz_name:
        return n_qubits * (reps + 1)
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

    else:
        raise ValueError(f"Unknown ansatz: {ansatz_name!r}")
