"""Method-registry refactor: legacy gate sequences frozen, controls validated.

``_legacy_reference_circuit`` is a verbatim copy of the pre-registry dispatch
in ``build_qnode`` — the statevector regression guarantees the refactor changes
nothing for the original 11 methods.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qft_vqe.ansatze import apply_ansatz, count_params
from qft_vqe.circuits import (
    METHOD_DESCRIPTIONS,
    METHOD_REGISTRY,
    SUPPORTED_METHODS,
    aqft,
    build_grad_fn,
    build_qnode,
    fractional_qft,
    random_entangler,
)
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS, build_pl_hamiltonian

LEGACY_METHODS = [
    "Standard", "QFT-Sandwich", "QFT-Only-Before", "QFT-Only-After",
    "AQFT2-Sandwich", "AQFT3-Sandwich", "AQFT2-Only-Before", "AQFT2-Only-After",
    "FracQFT-Sandwich-a05", "FracQFT-Only-Before-a05", "FracQFT-Only-After-a05",
]


def _legacy_reference_circuit(params, n_qubits, reps, ansatz_name, method):
    """Frozen copy of the pre-registry build_qnode dispatch (Phase 1 state)."""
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
    else:  # Standard
        apply_ansatz(params, n_qubits, reps, ansatz_name)


def _state_via_build_qnode(method, n, reps, ansatz_name, params):
    """Statevector of the production circuit (replicated via the same registry)."""
    from qft_vqe.circuits import build_state_prep

    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        build_state_prep(params, n, reps, ansatz_name, method)
        return qml.state()

    return circuit()


# ---------------------------------------------------------------------------
# Regression: registry reproduces every legacy gate sequence exactly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", LEGACY_METHODS)
def test_registry_matches_legacy_statevectors(method: str, rng) -> None:
    n, reps, ansatz_name = 4, 1, "EfficientSU2_linear"
    params = rng.uniform(-np.pi, np.pi, count_params(ansatz_name, n, reps))

    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def legacy():
        _legacy_reference_circuit(params, n, reps, ansatz_name, method)
        return qml.state()

    psi_new = _state_via_build_qnode(method, n, reps, ansatz_name, params)
    np.testing.assert_allclose(psi_new, legacy(), atol=1e-12)


def test_registry_api_consistency() -> None:
    assert set(LEGACY_METHODS) <= set(SUPPORTED_METHODS)
    assert list(METHOD_DESCRIPTIONS) == list(SUPPORTED_METHODS)
    assert set(METHOD_REGISTRY) == set(SUPPORTED_METHODS)


# ---------------------------------------------------------------------------
# Controls (F7): Hadamard layer and fixed random entangler
# ---------------------------------------------------------------------------

def _energy(method, n=4, reps=1, ansatz_name="EfficientSU2_linear", seed=3,
            model="TightBinding", ham_params=None):
    term_list = HAMILTONIAN_BUILDERS[model](n, **(ham_params or {}))
    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, method, ansatz_name, reps,
                          model=model, ham_params=ham_params or {})
    n_params = count_params(ansatz_name, n, reps) + METHOD_REGISTRY[method].extra_params
    params = np.random.default_rng(seed).uniform(-np.pi, np.pi, n_params)
    return float(circuit(params))


def test_hadamard_before_equals_qft_only_before() -> None:
    """The F2 identity wired end-to-end: same seed -> identical energy."""
    e_qft = _energy("QFT-Only-Before")
    e_had = _energy("Hadamard-Before")
    np.testing.assert_allclose(e_had, e_qft, atol=1e-12)


def test_hadamard_sandwich_runs() -> None:
    assert np.isfinite(_energy("Hadamard-Sandwich"))


def test_random_entangler_deterministic() -> None:
    n = 4
    U1 = qml.matrix(random_entangler, wire_order=range(n))(range(n), seed=1234)
    U2 = qml.matrix(random_entangler, wire_order=range(n))(range(n), seed=1234)
    U3 = qml.matrix(random_entangler, wire_order=range(n))(range(n), seed=99)
    np.testing.assert_allclose(U1, U2, atol=1e-15)
    assert not np.allclose(U1, U3)
    # unitary, and not the trivial Hadamard layer / identity
    np.testing.assert_allclose(U1.conj().T @ U1, np.eye(2**n), atol=1e-10)
    H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    H_layer = H1
    for _ in range(n - 1):
        H_layer = np.kron(H_layer, H1)
    assert not np.allclose(U1, np.eye(2**n), atol=1e-6)
    assert not np.allclose(U1, H_layer, atol=1e-6)


@pytest.mark.parametrize("method", ["RandomEntangler-Before", "RandomEntangler-Sandwich"])
def test_random_entangler_methods_run(method: str) -> None:
    assert np.isfinite(_energy(method))


# ---------------------------------------------------------------------------
# Trainable alpha (extra method parameter)
# ---------------------------------------------------------------------------

def test_trainable_alpha_param_count() -> None:
    assert METHOD_REGISTRY["FracQFT-Sandwich-train"].extra_params == 1


def test_trainable_alpha_matches_fixed_at_half(rng) -> None:
    """At alpha=0.5 the trainable sandwich must equal the fixed-a05 sandwich
    energy (states differ only by a global phase from H^alpha)."""
    n, reps, ansatz_name = 4, 1, "EfficientSU2_linear"
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n)
    H = build_pl_hamiltonian(n, term_list)
    theta = rng.uniform(-np.pi, np.pi, count_params(ansatz_name, n, reps))

    fixed = build_qnode(n, H, "FracQFT-Sandwich-a05", ansatz_name, reps)
    train = build_qnode(n, H, "FracQFT-Sandwich-train", ansatz_name, reps)
    e_fixed = float(fixed(theta))
    e_train = float(train(np.concatenate([theta, [0.5]])))
    np.testing.assert_allclose(e_train, e_fixed, atol=1e-10)


def test_trainable_alpha_gradient_flows(rng) -> None:
    n, reps, ansatz_name = 4, 1, "RealAmplitudes"
    term_list = HAMILTONIAN_BUILDERS["HeisenbergXXX"](n)
    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, "FracQFT-Sandwich-train", ansatz_name, reps)
    grad_fn = build_grad_fn(circuit)
    x = np.concatenate([
        rng.uniform(-np.pi, np.pi, count_params(ansatz_name, n, reps)), [0.5]
    ])
    g = grad_fn(x)
    assert g.shape == x.shape
    assert np.all(np.isfinite(g))
    # alpha-gradient consistent with central finite differences
    eps = 1e-6
    xp, xm = x.copy(), x.copy()
    xp[-1] += eps
    xm[-1] -= eps
    g_fd = (float(circuit(xp)) - float(circuit(xm))) / (2 * eps)
    np.testing.assert_allclose(g[-1], g_fd, atol=1e-6, rtol=1e-4)
