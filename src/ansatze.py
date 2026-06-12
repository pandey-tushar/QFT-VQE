from __future__ import annotations

import numpy as np
import pennylane as qml

SUPPORTED_ANSATZE: list[str] = [
    "EfficientSU2_linear",
    "EfficientSU2_circular",
    "RealAmplitudes",
    "HEA",
    "HVA",
]

# -----------------------------------------------------------------------------
# Hamiltonian Variational Ansatz (Wiersema et al., PRX Quantum 1, 020319 (2020))
#
# One parameter per term-group per layer; each group applies the Trotter-
# product form of exp(-i theta H_group) using PennyLane's two-qubit Ising
# gates (IsingXX(phi) = exp(-i phi/2 X@X), etc.). Reference states are the
# exactly-solvable-limit ground states of each model:
#   Heisenberg/XXZ : product of nearest-neighbour singlets (|01>-|10>)/sqrt(2)
#                    (dimer ground state; SU(2)-symmetric reference)
#   TransverseIsing: |+>^n (exact ground state as h -> infinity, since the
#                    field term is -h sum X)
#   TightBinding/XY: half-filled CDW basis state |0101...> (a particle-number
#                    correct Fock reference under Jordan-Wigner)
#   KitaevChain    : |11...1> (exact ground state as mu -> +infinity, since
#                    the field term is +(mu/2) sum Z). XX and YY get separate
#                    parameters — their Hamiltonian weights differ
#                    (-(t+delta)/2 vs -(t-delta)/2) — and no even/odd split is
#                    needed: all XX bonds mutually commute (likewise YY, Z),
#                    so each group is an exact exponential.
# -----------------------------------------------------------------------------

_HVA_LAYER_GROUPS: dict[str, tuple[str, ...]] = {
    "TightBinding":       ("xy_even", "xy_odd"),
    "XYModel":            ("xy_even", "xy_odd"),
    "HeisenbergXXX":      ("xyz_even", "xyz_odd"),
    "XXZModel":           ("xy_even", "xy_odd", "z_even", "z_odd"),
    "TransverseIsing_h3": ("zz_all", "x_all"),
    "KitaevChain":        ("xx_all", "yy_all", "z_all"),
}


def _hva_groups(model: str | None) -> tuple[str, ...]:
    if model is None or model not in _HVA_LAYER_GROUPS:
        raise ValueError(
            f"HVA requires model= one of {sorted(_HVA_LAYER_GROUPS)}; got {model!r}"
        )
    return _HVA_LAYER_GROUPS[model]


def _prepare_hva_reference(model: str, n_qubits: int) -> None:
    """Prepare the model's reference state with explicit gates (QNode-safe)."""
    if model in ("HeisenbergXXX", "XXZModel"):
        # Singlet on each pair (a, a+1):  X_b; H_a; CNOT_{a->b}; Z_a
        # |00> -> |01> -> (|01>+|11>)/sqrt2 -> (|01>+|10>)/sqrt2 -> (|01>-|10>)/sqrt2
        for a in range(0, n_qubits - 1, 2):
            b = a + 1
            qml.PauliX(wires=b)
            qml.Hadamard(wires=a)
            qml.CNOT(wires=[a, b])
            qml.PauliZ(wires=a)
    elif model == "TransverseIsing_h3":
        for w in range(n_qubits):
            qml.Hadamard(wires=w)
    elif model == "KitaevChain":
        for w in range(n_qubits):
            qml.PauliX(wires=w)
    else:  # TightBinding, XYModel
        for w in range(1, n_qubits, 2):
            qml.PauliX(wires=w)


def _apply_hva_group(group: str, theta, n_qubits: int) -> None:
    start = 0 if group.endswith("_even") else 1
    if group in ("xy_even", "xy_odd"):
        for i in range(start, n_qubits - 1, 2):
            qml.IsingXX(theta, wires=[i, i + 1])
            qml.IsingYY(theta, wires=[i, i + 1])
    elif group in ("xyz_even", "xyz_odd"):
        for i in range(start, n_qubits - 1, 2):
            qml.IsingXX(theta, wires=[i, i + 1])
            qml.IsingYY(theta, wires=[i, i + 1])
            qml.IsingZZ(theta, wires=[i, i + 1])
    elif group in ("z_even", "z_odd"):
        for i in range(start, n_qubits - 1, 2):
            qml.IsingZZ(theta, wires=[i, i + 1])
    elif group == "zz_all":
        for i in range(n_qubits - 1):
            qml.IsingZZ(theta, wires=[i, i + 1])
    elif group == "xx_all":
        for i in range(n_qubits - 1):
            qml.IsingXX(theta, wires=[i, i + 1])
    elif group == "yy_all":
        for i in range(n_qubits - 1):
            qml.IsingYY(theta, wires=[i, i + 1])
    elif group == "x_all":
        for i in range(n_qubits):
            qml.RX(theta, wires=i)
    elif group == "z_all":
        for i in range(n_qubits):
            qml.RZ(theta, wires=i)
    else:  # pragma: no cover - internal consistency guard
        raise ValueError(f"Unknown HVA group: {group!r}")


def count_params(
    ansatz_name: str, n_qubits: int, reps: int, *, model: str | None = None
) -> int:
    if ansatz_name == "HVA":
        return reps * len(_hva_groups(model))
    if ansatz_name == "HEA":
        return 2 * n_qubits * reps  # RY+RZ per wire per layer; no final layer
    if "EfficientSU2" in ansatz_name:
        return 2 * n_qubits * (reps + 1)
    if "RealAmplitudes" in ansatz_name:
        return n_qubits * (reps + 1)
    raise ValueError(f"Unknown ansatz: {ansatz_name!r}. Choose from {SUPPORTED_ANSATZE}")


def apply_ansatz(
    params: np.ndarray,
    n_qubits: int,
    reps: int,
    ansatz_name: str,
    *,
    model: str | None = None,
) -> None:
    """Apply ansatz gates in-place inside an open QNode context.

    `model` is required for (and only used by) HVA, which has a per-model
    layer structure and reference state.
    """
    if ansatz_name == "HVA":
        groups = _hva_groups(model)
        _prepare_hva_reference(model, n_qubits)  # type: ignore[arg-type]
        idx = 0
        for _ in range(reps):
            for group in groups:
                _apply_hva_group(group, params[idx], n_qubits)
                idx += 1
        return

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

    elif ansatz_name == "HEA":
        # Mirrors hea() from the retired standalone qft_vqe_hpc.py: EfficientSU2-style layers but
        # NO final rotation layer, so n_params = 2 * n_qubits * reps.
        for _ in range(reps):
            for i in range(n_qubits):
                qml.RY(params[idx], wires=i); idx += 1
            for i in range(n_qubits):
                qml.RZ(params[idx], wires=i); idx += 1
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

    else:
        raise ValueError(f"Unknown ansatz: {ansatz_name!r}")
