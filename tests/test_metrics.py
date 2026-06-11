"""Physics metrics (finding F6): exact ground-state API, the state QNode, and
fidelity — all free in statevector simulation."""
from __future__ import annotations

import numpy as np
import pytest

from qft_vqe.ansatze import count_params
from qft_vqe.circuits import METHOD_REGISTRY, build_qnode, build_state_qnode
from qft_vqe.hamiltonians import (
    HAMILTONIAN_BUILDERS,
    build_pl_hamiltonian,
    exact_ground_state,
)
from tests.conftest import term_list_to_dense


@pytest.mark.parametrize("model", ["TightBinding", "HeisenbergXXX", "TransverseIsing"])
def test_exact_ground_state_result(model: str) -> None:
    n = 4
    term_list = HAMILTONIAN_BUILDERS[model](n)
    gs = exact_ground_state(term_list, n)
    H = term_list_to_dense(term_list)
    # vector is the normalized ground eigenvector
    np.testing.assert_allclose(np.linalg.norm(gs.vector), 1.0, rtol=1e-12)
    np.testing.assert_allclose(H @ gs.vector, gs.energy * gs.vector, atol=1e-10)
    evals = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(gs.energy, evals[0], rtol=1e-12)
    np.testing.assert_allclose(gs.gap, evals[1] - evals[0], rtol=1e-9, atol=1e-12)
    assert gs.degeneracy == 1


@pytest.mark.parametrize("method", ["Standard", "QFT-Sandwich", "FFT-Sandwich",
                                    "FracQFT-Sandwich-train"])
def test_state_qnode_consistent_with_energy_qnode(method: str, rng) -> None:
    """<psi|H|psi> computed from the state QNode must equal the energy QNode —
    the two share one gate program (build_state_prep), this test pins it."""
    n, reps, ansatz = 4, 1, "EfficientSU2_linear"
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n)
    H_pl = build_pl_hamiltonian(n, term_list)
    H = term_list_to_dense(term_list)

    kwargs = dict(model="TightBinding", ham_params={"t": 1.0})
    energy_qnode = build_qnode(n, H_pl, method, ansatz, reps, **kwargs)
    state_qnode = build_state_qnode(n, method, ansatz, reps, **kwargs)

    n_params = count_params(ansatz, n, reps) + METHOD_REGISTRY[method].extra_params
    params = rng.uniform(-np.pi, np.pi, n_params)
    psi = np.asarray(state_qnode(params))
    e_state = float(np.vdot(psi, H @ psi).real)
    np.testing.assert_allclose(e_state, float(energy_qnode(params)), atol=1e-10)


def test_tfim_plus_state_fidelity_sanity() -> None:
    """At h/J = 3 the exact TFIM ground state is close to |+>^n."""
    n = 4
    term_list = HAMILTONIAN_BUILDERS["TransverseIsing"](n, J=1.0, h=3.0)
    gs = exact_ground_state(term_list, n)
    plus = np.full(2**n, 1.0 / 2 ** (n / 2), dtype=complex)
    fidelity = abs(np.vdot(gs.vector, plus)) ** 2
    assert 0.9 < fidelity < 1.0
