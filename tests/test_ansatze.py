"""Structural validation of the variational ansaetze."""
from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qft_vqe.ansatze import SUPPORTED_ANSATZE, apply_ansatz, count_params


def _tape_for(ansatz_name: str, n: int, reps: int):
    n_params = count_params(ansatz_name, n, reps)
    params = np.arange(1, n_params + 1, dtype=float)  # distinct, nonzero
    return qml.tape.make_qscript(apply_ansatz)(params, n, reps, ansatz_name), n_params


# HVA is model-aware (parametrized per Hamiltonian) and covered in test_hva.py;
# these structural tests target the legacy hardware-efficient scheme.
LEGACY_ANSATZE = [a for a in SUPPORTED_ANSATZE if a != "HVA"]


@pytest.mark.parametrize("ansatz_name", LEGACY_ANSATZE)
@pytest.mark.parametrize("n,reps", [(2, 1), (4, 1), (4, 2), (6, 3)])
def test_count_params_matches_consumed(ansatz_name: str, n: int, reps: int) -> None:
    """Every declared parameter is consumed by exactly one rotation gate."""
    tape, n_params = _tape_for(ansatz_name, n, reps)
    rot_params = [
        float(op.parameters[0]) for op in tape.operations if op.name in ("RY", "RZ")
    ]
    assert len(rot_params) == n_params
    # Parameters appear in order and each exactly once
    np.testing.assert_allclose(sorted(rot_params), np.arange(1, n_params + 1))


@pytest.mark.parametrize("n,reps", [(3, 1), (4, 2)])
def test_circular_adds_one_cnot_per_rep(n: int, reps: int) -> None:
    tape_lin, _ = _tape_for("EfficientSU2_linear", n, reps)
    tape_circ, _ = _tape_for("EfficientSU2_circular", n, reps)

    def cnots(tape) -> int:
        return sum(1 for op in tape.operations if op.name == "CNOT")

    assert cnots(tape_circ) == cnots(tape_lin) + reps


@pytest.mark.parametrize("n,reps", [(2, 1), (4, 2)])
def test_real_amplitudes_state_is_real(n: int, reps: int, rng) -> None:
    """RY + CNOT only => real orthogonal circuit => real statevector."""
    params = rng.uniform(-np.pi, np.pi, count_params("RealAmplitudes", n, reps))
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        apply_ansatz(params, n, reps, "RealAmplitudes")
        return qml.state()

    np.testing.assert_allclose(np.imag(circuit()), 0.0, atol=1e-12)


def test_unknown_ansatz_raises() -> None:
    with pytest.raises(ValueError, match="Unknown ansatz"):
        count_params("NotAnAnsatz", 4, 1)
    with pytest.raises(ValueError, match="Unknown ansatz"):
        apply_ansatz(np.zeros(8), 4, 1, "NotAnAnsatz")
