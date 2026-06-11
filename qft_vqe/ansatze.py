from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pennylane as qml

SUPPORTED_ANSATZE: list[str] = [
    "EfficientSU2_linear",
    "EfficientSU2_circular",
    "RealAmplitudes",
    "HVA",
]

# Hardware-efficient ansaetze start from random angles in [-pi, pi]; HVA starts
# from small perturbations of its physical reference state (standard practice,
# cf. Wiersema et al., PRX Quantum 1, 020319 (2020)).
_HE_INIT_SCALE = np.pi
_HVA_INIT_SCALE = 0.01 * np.pi


@dataclass(frozen=True)
class AnsatzSpec:
    """Everything the runner needs to use an ansatz.

    Attributes
    ----------
    name : str
    n_params : int
        Number of trainable ansatz parameters (method extras not included).
    apply : callable(params) -> None
        Queues the ansatz gates inside an open QNode context.
    prepare_reference : callable() -> None or None
        Queues the reference-state preparation (before the ansatz gates);
        None means start from |0...0>.
    init_scale : float
        Half-width of the uniform initial-parameter distribution.
    """

    name: str
    n_params: int
    apply: Callable[[np.ndarray], None]
    prepare_reference: Callable[[], None] | None
    init_scale: float


def count_params(ansatz_name: str, n_qubits: int, reps: int) -> int:
    if "EfficientSU2" in ansatz_name:
        return 2 * n_qubits * (reps + 1)
    if "RealAmplitudes" in ansatz_name:
        return n_qubits * (reps + 1)
    if ansatz_name == "HVA":
        raise ValueError("HVA parameter count depends on the model — use get_ansatz()")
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


# ---------------------------------------------------------------------------
# Hamiltonian Variational Ansatz (HVA)
# ---------------------------------------------------------------------------
# Layer structure per model (one trainable angle per term GROUP per layer;
# terms within a group commute, so exp(-i theta sum) factorizes exactly into
# IsingXX/YY/ZZ gates — qml.IsingXX(phi) = exp(-i phi XX / 2)):
#
#   TightBinding / XYModel : even-bond hopping, odd-bond hopping      (2/layer)
#   HeisenbergXXX          : even-bond XX+YY+ZZ, odd-bond XX+YY+ZZ    (2/layer)
#   XXZModel               : even/odd x (XY part, ZZ part)            (4/layer)
#   TransverseIsing        : even-bond ZZ, odd-bond ZZ, X field       (3/layer)
#
# Reference states (exact ground state of the even-bond sub-Hamiltonian, the
# standard HVA warm start):
#   TightBinding           : "triplet" pairs (|01> + |10>)/sqrt(2)
#   XY / Heisenberg / XXZ  : singlet pairs  (|01> - |10>)/sqrt(2)
#   TransverseIsing        : |+>^n (exact GS of the field term)

_HVA_MODEL_ALIASES = {
    "TransverseIsing_h3": "TransverseIsing",
}
_HVA_PARAMS_PER_LAYER = {
    "TightBinding": 2,
    "XYModel": 2,
    "HeisenbergXXX": 2,
    "XXZModel": 4,
    "TransverseIsing": 3,
}


def _hva_bonds(n_qubits: int, boundary: str) -> tuple[list, list]:
    even = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
    if boundary == "pbc" and n_qubits > 2:
        odd.append((n_qubits - 1, 0))
    return even, odd


def _prepare_pair_state(n_qubits: int, singlet: bool) -> None:
    """Product of two-site entangled pairs on (0,1), (2,3), ...

    |00> -X(b)-> |01> -H(a)[-Z(a)]-> CNOT(a,b) -> (|01> +/- |10>)/sqrt(2);
    the Z gives the singlet (minus) sign. An unpaired last site stays |0>.
    """
    for a in range(0, n_qubits - 1, 2):
        b = a + 1
        qml.PauliX(wires=b)
        qml.Hadamard(wires=a)
        if singlet:
            qml.PauliZ(wires=a)
        qml.CNOT(wires=[a, b])


def _apply_hva(
    params: np.ndarray, n_qubits: int, reps: int, model: str, boundary: str
) -> None:
    even, odd = _hva_bonds(n_qubits, boundary)
    idx = 0
    for _ in range(reps):
        if model in ("TightBinding", "XYModel"):
            for bonds in (even, odd):
                theta = params[idx]; idx += 1
                for (a, b) in bonds:
                    qml.IsingXX(theta, wires=[a, b])
                    qml.IsingYY(theta, wires=[a, b])
        elif model == "HeisenbergXXX":
            for bonds in (even, odd):
                theta = params[idx]; idx += 1
                for (a, b) in bonds:
                    qml.IsingXX(theta, wires=[a, b])
                    qml.IsingYY(theta, wires=[a, b])
                    qml.IsingZZ(theta, wires=[a, b])
        elif model == "XXZModel":
            for bonds in (even, odd):
                theta_xy = params[idx]; idx += 1
                theta_z = params[idx]; idx += 1
                for (a, b) in bonds:
                    qml.IsingXX(theta_xy, wires=[a, b])
                    qml.IsingYY(theta_xy, wires=[a, b])
                    qml.IsingZZ(theta_z, wires=[a, b])
        elif model == "TransverseIsing":
            for bonds in (even, odd):
                theta = params[idx]; idx += 1
                for (a, b) in bonds:
                    qml.IsingZZ(theta, wires=[a, b])
            theta_h = params[idx]; idx += 1
            for w in range(n_qubits):
                qml.RX(theta_h, wires=w)
        else:  # pragma: no cover — guarded in get_ansatz
            raise ValueError(f"HVA does not support model {model!r}")


def get_ansatz(
    ansatz_name: str,
    n_qubits: int,
    reps: int,
    model: str | None = None,
    ham_params: dict | None = None,
) -> AnsatzSpec:
    """Resolve an ansatz name to an :class:`AnsatzSpec`.

    Legacy hardware-efficient ansaetze are wrapped unchanged (no reference
    state, init scale pi). "HVA" is model-aware and requires ``model``.
    """
    if ansatz_name != "HVA":
        n_params = count_params(ansatz_name, n_qubits, reps)
        return AnsatzSpec(
            name=ansatz_name,
            n_params=n_params,
            apply=lambda p: apply_ansatz(p, n_qubits, reps, ansatz_name),
            prepare_reference=None,
            init_scale=_HE_INIT_SCALE,
        )

    if model is None:
        raise ValueError("HVA requires the model name (it is Hamiltonian-aware)")
    canonical = _HVA_MODEL_ALIASES.get(model, model)
    if canonical not in _HVA_PARAMS_PER_LAYER:
        raise ValueError(
            f"HVA does not support model {model!r}; "
            f"supported: {sorted(_HVA_PARAMS_PER_LAYER)}"
        )
    boundary = (ham_params or {}).get("boundary", "obc")

    if canonical == "TransverseIsing":
        def prepare_reference() -> None:
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
    else:
        singlet = canonical != "TightBinding"

        def prepare_reference() -> None:
            _prepare_pair_state(n_qubits, singlet=singlet)

    return AnsatzSpec(
        name="HVA",
        n_params=_HVA_PARAMS_PER_LAYER[canonical] * reps,
        apply=lambda p: _apply_hva(p, n_qubits, reps, canonical, boundary),
        prepare_reference=prepare_reference,
        init_scale=_HVA_INIT_SCALE,
    )
