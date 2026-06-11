"""Fermionic basis-rotation methods (the physically-correct momentum transform)
and the true matrix-power fractional QFT.

Physics being validated (finding F3): free-fermion chains are diagonalized by a
single-particle basis rotation — for OBC the DST-I eigenbasis
``phi_k(j) = sqrt(2/(n+1)) sin((j+1)(k+1) pi/(n+1))`` of the hopping matrix,
NOT by the qubit QFT. Under Jordan-Wigner this rotation is the Givens network
implemented by ``qml.BasisRotation`` (Kivlichan et al., PRL 120, 110501).
The decisive test: rotating the mode-occupation Fock state with all
negative-energy modes filled must produce an exact eigenstate of the
TightBinding Hamiltonian with energy sum_{eps_k<0} eps_k.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS, build_pl_hamiltonian
from qft_vqe.transforms import (
    adjacent_givens_decomposition,
    dst_i_matrix,
    mode_transform_matrix,
    true_fractional_qft_matrix,
)
from tests.conftest import dft_matrix, term_list_to_dense

# ---------------------------------------------------------------------------
# DST-I single-particle eigenbasis (OBC)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 6, 8])
def test_dst_i_orthogonal_and_involutory(n: int) -> None:
    S = dst_i_matrix(n)
    np.testing.assert_allclose(S @ S.T, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(S, S.T, atol=1e-12)       # symmetric
    np.testing.assert_allclose(S @ S, np.eye(n), atol=1e-12)  # self-inverse


@pytest.mark.parametrize("n", [2, 4, 6])
def test_dst_i_diagonalizes_obc_hopping(n: int) -> None:
    """S h S^T = diag(eps), h = -t adjacency, eps_k = -2t cos((k+1)pi/(n+1))."""
    t = 1.0
    h = np.zeros((n, n))
    for i in range(n - 1):
        h[i, i + 1] = h[i + 1, i] = -t
    S = dst_i_matrix(n)
    eps = -2.0 * t * np.cos((np.arange(n) + 1) * np.pi / (n + 1))
    np.testing.assert_allclose(S @ h @ S.T, np.diag(eps), atol=1e-12)


# ---------------------------------------------------------------------------
# The decisive tests for our own Givens network (qml.BasisRotation was found to
# implement a NON-relabeling unitary for e.g. the n=6 DST-I, so we build the
# network ourselves — see transforms.adjacent_givens_decomposition).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8])
def test_adjacent_givens_decomposition_reconstructs(n: int, rng) -> None:
    """W = G_1^T ... G_m^T D must hold exactly for random orthogonal W."""
    from scipy.stats import ortho_group

    W = ortho_group.rvs(n, random_state=np.random.RandomState(n))
    rotations, signs = adjacent_givens_decomposition(W)
    A = np.diag(signs).astype(float)
    for i, theta in reversed(rotations):
        G = np.eye(n)
        c, s = np.cos(theta), np.sin(theta)
        G[i, i] = c; G[i, i + 1] = -s
        G[i + 1, i] = s; G[i + 1, i + 1] = c  # G^T of the elimination rotation
        A = G @ A
    np.testing.assert_allclose(A, W, atol=1e-10)


@pytest.mark.parametrize("n", [2, 4, 6, 8])
@pytest.mark.parametrize("model,boundary", [
    ("TightBinding", "obc"),
    ("XYModel", "obc"),
])
def test_mode_rotation_diagonalizes_free_fermions(n: int, model: str, boundary: str) -> None:
    """U^dag H U must be exactly diagonal with min(diag) = E_GS (OBC chains)."""
    from qft_vqe.circuits import apply_mode_rotation

    ham_params = {"boundary": boundary}
    W = mode_transform_matrix(model, n, ham_params)
    U = qml.matrix(apply_mode_rotation, wire_order=range(n))(range(n), W)
    term_list = HAMILTONIAN_BUILDERS[model](n, **ham_params)
    H = term_list_to_dense(term_list)
    e_gs = float(np.linalg.eigvalsh(H)[0])

    D = U.conj().T @ H @ U
    off_diag = float(np.max(np.abs(D - np.diag(np.diag(D)))))
    assert off_diag < 1e-8, f"off-diagonal residue {off_diag}"
    np.testing.assert_allclose(float(np.min(np.diag(D).real)), e_gs, rtol=1e-9)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_mode_rotation_prepares_tb_ground_state(n: int) -> None:
    """Fock state with eps_k < 0 modes occupied -> exact TB ground state.

    This pins the wire<->mode convention of apply_mode_rotation:
    U c^dag_k U^dag = sum_j W_jk c^dag_j (mode k lives on wire k).
    """
    from qft_vqe.circuits import apply_mode_rotation

    t = 1.0
    eps = -2.0 * t * np.cos((np.arange(n) + 1) * np.pi / (n + 1))
    occupations = (eps < 0).astype(int)
    e_expected = float(eps[eps < 0].sum())
    W = mode_transform_matrix("TightBinding", n, {"t": t})

    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def prep():
        qml.BasisState(occupations, wires=range(n))
        apply_mode_rotation(range(n), W)
        return qml.state()

    psi = np.asarray(prep())
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n, t=t)
    H = term_list_to_dense(term_list)
    Hpsi = H @ psi
    np.testing.assert_allclose(Hpsi, e_expected * psi, atol=1e-8)
    np.testing.assert_allclose(np.vdot(psi, Hpsi).real, e_expected, rtol=1e-10)


@pytest.mark.parametrize("n", [4])
def test_fft_only_after_measures_rotated_hamiltonian(n: int, rng) -> None:
    """End-to-end wiring check: 'Ansatz -> U^dag' then measuring H must equal
    measuring the rotated Hamiltonian U H U^dag in the plain ansatz state."""
    from qft_vqe.ansatze import apply_ansatz, count_params
    from qft_vqe.circuits import build_qnode
    from qft_vqe.hamiltonians import build_pl_hamiltonian

    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n)
    H_dense = term_list_to_dense(term_list)
    H = build_pl_hamiltonian(n, term_list)
    params = rng.uniform(-np.pi, np.pi, count_params("RealAmplitudes", n, 1))

    circuit = build_qnode(n, H, "FFT-Only-After", "RealAmplitudes", 1,
                          model="TightBinding", ham_params={})
    e_method = float(circuit(params))

    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def plain_state():
        apply_ansatz(params, n, 1, "RealAmplitudes")
        return qml.state()

    psi = np.asarray(plain_state())
    from qft_vqe.circuits import apply_mode_rotation

    W = mode_transform_matrix("TightBinding", n, {})
    U = qml.matrix(apply_mode_rotation, wire_order=range(n))(range(n), W)
    # post-layer is adjoint(apply_mode_rotation): |psi'> = U^dag |psi>, so the
    # measured energy is <psi| U H U^dag |psi> — the rotated Hamiltonian.
    psi_rot = U.conj().T @ psi
    e_rotated = float(np.vdot(psi_rot, H_dense @ psi_rot).real)
    np.testing.assert_allclose(e_method, e_rotated, atol=1e-10)


@pytest.mark.parametrize("method", ["FFT-Sandwich", "FFT-Only-Before", "FFT-Only-After"])
def test_fft_methods_run(method: str, rng) -> None:
    from qft_vqe.ansatze import count_params
    from qft_vqe.circuits import build_qnode

    n, reps = 4, 1
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n)
    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, method, "EfficientSU2_linear", reps,
                          model="TightBinding", ham_params={"t": 1.0})
    params = rng.uniform(-np.pi, np.pi, count_params("EfficientSU2_linear", n, reps))
    assert np.isfinite(float(circuit(params)))


def test_fft_method_requires_model() -> None:
    from qft_vqe.circuits import build_qnode

    term_list = HAMILTONIAN_BUILDERS["TightBinding"](4)
    H = build_pl_hamiltonian(4, term_list)
    with pytest.raises(ValueError, match="model"):
        build_qnode(4, H, "FFT-Sandwich", "RealAmplitudes", 1)  # no model given


# ---------------------------------------------------------------------------
# True fractional QFT (matrix power of the DFT unitary)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3])
def test_true_frac_qft_endpoints(n: int) -> None:
    np.testing.assert_allclose(
        true_fractional_qft_matrix(n, 0.0), np.eye(2**n), atol=1e-10
    )
    np.testing.assert_allclose(
        true_fractional_qft_matrix(n, 1.0), dft_matrix(n), atol=1e-10
    )


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("a,b", [(0.5, 0.5), (0.25, 0.5)])
def test_true_frac_qft_group_property(n: int, a: float, b: float) -> None:
    Fa = true_fractional_qft_matrix(n, a)
    Fb = true_fractional_qft_matrix(n, b)
    Fab = true_fractional_qft_matrix(n, a + b)
    np.testing.assert_allclose(Fa @ Fb, Fab, atol=1e-10)


@pytest.mark.parametrize("n", [2, 3])
def test_true_frac_qft_unitary_and_adjoint(n: int) -> None:
    F = true_fractional_qft_matrix(n, 0.5)
    np.testing.assert_allclose(F.conj().T @ F, np.eye(2**n), atol=1e-10)
    np.testing.assert_allclose(
        true_fractional_qft_matrix(n, -0.5), F.conj().T, atol=1e-10
    )


@pytest.mark.parametrize(
    "method",
    ["TrueFracQFT-Sandwich-a05", "TrueFracQFT-Only-Before-a05", "TrueFracQFT-Only-After-a05"],
)
def test_true_frac_qft_methods_run(method: str, rng) -> None:
    from qft_vqe.ansatze import count_params
    from qft_vqe.circuits import build_qnode

    n, reps = 4, 1
    term_list = HAMILTONIAN_BUILDERS["XYModel"](n)
    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, method, "RealAmplitudes", reps)
    params = rng.uniform(-np.pi, np.pi, count_params("RealAmplitudes", n, reps))
    assert np.isfinite(float(circuit(params)))
