"""Hamiltonian Variational Ansatz baseline (Wiersema et al., PRX Quantum 1, 020319).

Design contract: ``get_ansatz`` returns an :class:`AnsatzSpec` whose
``prepare_reference`` produces the exact ground state of the EVEN-BOND
sub-Hamiltonian (the standard HVA reference: at theta = 0 the ansatz energy
equals that sub-Hamiltonian's exact ground energy evaluated on the full H...
more precisely the reference state is an eigenstate of the even-bond part);
``init_scale`` is small (0.01 pi) so optimization starts near the reference.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qft_vqe.ansatze import SUPPORTED_ANSATZE, AnsatzSpec, count_params, get_ansatz
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS, build_pl_hamiltonian
from tests.conftest import term_list_to_dense

HVA_MODELS = ["TightBinding", "HeisenbergXXX", "XYModel", "XXZModel", "TransverseIsing"]
PARAMS_PER_LAYER = {
    "TightBinding": 2,       # even/odd hopping bonds
    "XYModel": 2,
    "HeisenbergXXX": 2,      # even/odd full SU(2) bonds
    "XXZModel": 4,           # even/odd x (XY part, ZZ part)
    "TransverseIsing": 3,    # even/odd ZZ + field layer
}


def test_legacy_ansatze_unchanged_via_spec(rng) -> None:
    """get_ansatz must wrap the legacy ansaetze without changing behavior."""
    n, reps = 4, 2
    for name in SUPPORTED_ANSATZE:
        if name == "HVA":
            continue
        spec = get_ansatz(name, n, reps)
        assert isinstance(spec, AnsatzSpec)
        assert spec.n_params == count_params(name, n, reps)
        assert spec.prepare_reference is None
        np.testing.assert_allclose(spec.init_scale, np.pi)


@pytest.mark.parametrize("model", HVA_MODELS)
@pytest.mark.parametrize("reps", [1, 3])
def test_hva_param_count(model: str, reps: int) -> None:
    spec = get_ansatz("HVA", 6, reps, model=model, ham_params={})
    assert spec.n_params == PARAMS_PER_LAYER[model] * reps
    assert spec.init_scale < 0.1  # small-angle init near the reference state


def test_hva_requires_model() -> None:
    with pytest.raises(ValueError, match="model"):
        get_ansatz("HVA", 4, 1)


def _even_bond_sub_hamiltonian(model: str, n: int) -> np.ndarray:
    """Dense matrix of only the even bonds (0,1), (2,3), ... of the model."""
    full = HAMILTONIAN_BUILDERS[model](n)
    even_terms = []
    for p_str, coeff in full:
        sites = [i for i, ch in enumerate(p_str) if ch != "I"]
        if len(sites) == 2 and sites[0] % 2 == 0 and sites[1] == sites[0] + 1:
            even_terms.append((p_str, coeff))
    return term_list_to_dense(even_terms)


@pytest.mark.parametrize("model", ["TightBinding", "HeisenbergXXX", "XYModel", "XXZModel"])
@pytest.mark.parametrize("n", [4, 6])
def test_hva_reference_is_even_bond_ground_state(model: str, n: int) -> None:
    """The reference product state must be the exact GS of the even-bond part."""
    spec = get_ansatz("HVA", n, 1, model=model, ham_params={})
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def ref_state():
        spec.prepare_reference()
        return qml.state()

    psi = np.asarray(ref_state())
    H_even = _even_bond_sub_hamiltonian(model, n)
    e_ref = float(np.vdot(psi, H_even @ psi).real)
    e_min = float(np.linalg.eigvalsh(H_even)[0])
    np.testing.assert_allclose(e_ref, e_min, atol=1e-10)


def test_hva_tfim_reference_is_plus_state() -> None:
    """TFIM reference = |+>^n (exact GS of the field term, the h >> J limit)."""
    n = 4
    spec = get_ansatz("HVA", n, 1, model="TransverseIsing", ham_params={"h": 3.0})
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def ref_state():
        spec.prepare_reference()
        return qml.state()

    expected = np.full(2**n, 1.0 / 2 ** (n / 2), dtype=complex)
    np.testing.assert_allclose(np.asarray(ref_state()), expected, atol=1e-12)


@pytest.mark.parametrize("model", HVA_MODELS)
def test_hva_energy_finite_and_below_zero_state(model: str, rng) -> None:
    """HVA with small random angles must beat the trivial |0...0> energy."""
    n, reps = 4, 2
    ham_params = {"h": 3.0} if model == "TransverseIsing" else {}
    term_list = HAMILTONIAN_BUILDERS[model](n, **ham_params)
    H_dense = term_list_to_dense(term_list)
    e_zero_state = float(H_dense[0, 0].real)  # <0...0|H|0...0>

    from qft_vqe.circuits import build_qnode

    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, "Standard", "HVA", reps,
                          model=model, ham_params=ham_params)
    spec = get_ansatz("HVA", n, reps, model=model, ham_params=ham_params)
    params = rng.uniform(-spec.init_scale, spec.init_scale, spec.n_params)
    e = float(circuit(params))
    assert np.isfinite(e)
    assert e < e_zero_state + 1e-9


def test_hva_gradient_flows(rng) -> None:
    from qft_vqe.circuits import build_grad_fn, build_qnode

    n, reps, model = 4, 2, "HeisenbergXXX"
    term_list = HAMILTONIAN_BUILDERS[model](n)
    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, "Standard", "HVA", reps, model=model, ham_params={})
    spec = get_ansatz("HVA", n, reps, model=model, ham_params={})
    x = rng.uniform(-spec.init_scale, spec.init_scale, spec.n_params)
    g = build_grad_fn(circuit)(x)
    assert g.shape == (spec.n_params,)
    assert np.all(np.isfinite(g))
    assert np.linalg.norm(g) > 1e-8  # no barren start from the reference
