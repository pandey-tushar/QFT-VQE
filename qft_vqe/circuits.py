from __future__ import annotations

import pennylane as qml
from .ansatze import apply_ansatz

SUPPORTED_METHODS: list[str] = [
    "Standard",
    "QFT-Sandwich",
    "QFT-Only-Before",
    "QFT-Only-After",
]

METHOD_DESCRIPTIONS: dict[str, str] = {
    "Standard":        "Ansatz only (no QFT)",
    "QFT-Sandwich":    "QFT → Ansatz → QFT†  (ansatz in momentum space)",
    "QFT-Only-Before": "QFT → Ansatz          (enter momentum space)",
    "QFT-Only-After":  "Ansatz → QFT†         (project to momentum space)",
}


def build_qnode(
    n_qubits: int,
    hamiltonian: qml.Hamiltonian,
    method: str,
    ansatz_name: str,
    reps: int,
    device_name: str = "default.qubit",
) -> qml.QNode:
    """Return a compiled QNode for the given method/ansatz combination."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method: {method!r}. Choose from {SUPPORTED_METHODS}")

    dev = qml.device(device_name, wires=n_qubits, shots=None)

    @qml.qnode(dev, interface="numpy")
    def circuit(params):
        if method == "QFT-Sandwich":
            qml.QFT(wires=range(n_qubits))
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            qml.adjoint(qml.QFT)(wires=range(n_qubits))
        elif method == "QFT-Only-Before":
            qml.QFT(wires=range(n_qubits))
            apply_ansatz(params, n_qubits, reps, ansatz_name)
        elif method == "QFT-Only-After":
            apply_ansatz(params, n_qubits, reps, ansatz_name)
            qml.adjoint(qml.QFT)(wires=range(n_qubits))
        else:  # Standard
            apply_ansatz(params, n_qubits, reps, ansatz_name)
        return qml.expval(hamiltonian)

    return circuit
