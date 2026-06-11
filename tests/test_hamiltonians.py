"""Physics validation of the Hamiltonian builders against analytic results.

Every model is validated two independent ways:

1. Cross-check of ``exact_ground_state_energy`` (PennyLane ``qml.matrix`` path)
   against a raw ``np.kron`` reconstruction of the same term list.
2. Analytic free-fermion / small-system references where they exist:

   * TightBinding (OBC):  H = -t * sum_i (c^dag_i c_{i+1} + h.c.) after JW, so the
     single-particle spectrum is eps_k = -2t cos(k pi/(n+1)), k = 1..n, and the
     many-body ground energy fills all negative modes:  E_GS = sum_{eps_k<0} eps_k.
   * XYModel (OBC): identical structure with hopping +2J, eps_k = 4J cos(k pi/(n+1)).
   * TransverseIsing (OBC): Lieb-Schultz-Mattis quadratic form. With
     H = sum c^dag A c + (1/2) sum (c^dag B c^dag + h.c.) + const one finds
     E_GS = const + (Tr A - sum_k Lambda_k)/2 where Lambda_k are the singular
     values of (A - B).  For H = -J sum Z_i Z_{i+1} - h sum X_i (OBC) the
     rotated (X<->Z) JW derivation gives A = 2h*I - J*adj, B_{i,i+1} = -J =
     -B_{i+1,i}, const = -h*n, hence Tr A = 2hn and

         E_GS = -(1/2) * sum_k  singular_values(2h*I - 2J*L)_k ,

     with L the lower-shift matrix (L_{i+1,i} = 1).  Sanity limits: n=1 gives
     -h (single spin); h->0, n=2 gives -J (classical bond).
   * HeisenbergXXX, n=2:  J(XX+YY+ZZ) has spectrum {-3J, J, J, J} (singlet GS).
   * XXZ, n=2: ground state (|01>-|10>)/sqrt(2) with E = -Jz - 2Jxy.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qft_vqe.hamiltonians import (
    HAMILTONIAN_BUILDERS,
    build_pl_hamiltonian,
    exact_ground_state_energy,
)
from tests.conftest import term_list_to_dense

ALL_MODELS = list(HAMILTONIAN_BUILDERS)


# ---------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ALL_MODELS)
@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_hermitian(model: str, n: int) -> None:
    term_list = HAMILTONIAN_BUILDERS[model](n)
    H = qml.matrix(build_pl_hamiltonian(n, term_list), wire_order=range(n))
    np.testing.assert_allclose(H, H.conj().T, atol=1e-12)


@pytest.mark.parametrize("model", ALL_MODELS)
@pytest.mark.parametrize("n", [2, 4, 6, 8])
def test_exact_energy_vs_independent_kron(model: str, n: int) -> None:
    """qml.matrix path must agree with a raw np.kron reconstruction."""
    term_list = HAMILTONIAN_BUILDERS[model](n)
    H_dense = term_list_to_dense(term_list)
    e_ref = float(np.linalg.eigvalsh(H_dense)[0])
    e_pkg = exact_ground_state_energy(term_list, n)
    np.testing.assert_allclose(e_pkg, e_ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Analytic free-fermion references
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("t", [1.0, 0.7])
def test_tight_binding_analytic_obc(n: int, t: float) -> None:
    eps = -2.0 * t * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
    e_analytic = float(eps[eps < 0].sum())
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n, t=t)
    np.testing.assert_allclose(
        exact_ground_state_energy(term_list, n), e_analytic, rtol=1e-10
    )


def test_tight_binding_n4_is_minus_sqrt5() -> None:
    """n=4, t=1: E_GS = -(2cos(pi/5) + 2cos(2pi/5)) = -sqrt(5)."""
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](4, t=1.0)
    np.testing.assert_allclose(
        exact_ground_state_energy(term_list, 4), -np.sqrt(5.0), rtol=1e-12
    )


@pytest.mark.parametrize("n", [2, 4, 6, 8, 10])
def test_xy_analytic_obc(n: int) -> None:
    J = 1.0
    eps = 4.0 * J * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
    e_analytic = float(eps[eps < 0].sum())
    term_list = HAMILTONIAN_BUILDERS["XYModel"](n, J=J)
    np.testing.assert_allclose(
        exact_ground_state_energy(term_list, n), e_analytic, rtol=1e-10
    )


def _tfim_free_fermion_energy(n: int, J: float, h: float) -> float:
    """Lieb-Schultz-Mattis reference: E_GS = -(1/2) sum_k svd(2h*I - 2J*L)_k."""
    M = 2.0 * h * np.eye(n)
    for i in range(n - 1):
        M[i + 1, i] -= 2.0 * J
    return -0.5 * float(np.linalg.svd(M, compute_uv=False).sum())


@pytest.mark.parametrize("n", [2, 4, 6, 8, 10])
@pytest.mark.parametrize("h", [0.5, 1.0, 3.0])
def test_tfim_free_fermion(n: int, h: float) -> None:
    term_list = HAMILTONIAN_BUILDERS["TransverseIsing_h3"](n, J=1.0, h=h)
    np.testing.assert_allclose(
        exact_ground_state_energy(term_list, n),
        _tfim_free_fermion_energy(n, J=1.0, h=h),
        rtol=1e-10,
    )


# ---------------------------------------------------------------------------
# Small-system exact values
# ---------------------------------------------------------------------------

def test_heisenberg_two_site_singlet() -> None:
    term_list = HAMILTONIAN_BUILDERS["HeisenbergXXX"](2, J=1.0)
    np.testing.assert_allclose(exact_ground_state_energy(term_list, 2), -3.0, rtol=1e-12)
    # Full spectrum {-3J, J, J, J}
    spec = np.linalg.eigvalsh(term_list_to_dense(term_list))
    np.testing.assert_allclose(spec, [-3.0, 1.0, 1.0, 1.0], atol=1e-12)


def test_xxz_two_site() -> None:
    Jxy, Jz = 1.0, 0.5
    term_list = HAMILTONIAN_BUILDERS["XXZModel"](2, Jxy=Jxy, Jz=Jz)
    np.testing.assert_allclose(
        exact_ground_state_energy(term_list, 2), -Jz - 2.0 * Jxy, rtol=1e-12
    )


# ---------------------------------------------------------------------------
# Spectral-gap guard (new API — Phase 1)
# ---------------------------------------------------------------------------

def test_spectral_gap_nondegenerate_at_benchmark_sizes() -> None:
    from qft_vqe.hamiltonians import exact_spectral_gap

    for model in ALL_MODELS:
        for n in [4, 6, 8]:
            term_list = HAMILTONIAN_BUILDERS[model](n)
            gap = exact_spectral_gap(term_list, n)
            assert gap > 1e-9, f"{model} n={n}: gap {gap} unexpectedly degenerate"


def test_assert_nondegenerate_raises_on_degenerate_gs() -> None:
    """TightBinding with odd n has a zero mode (eps=0 at k=(n+1)/2) => 2-fold GS."""
    from qft_vqe.hamiltonians import assert_nondegenerate_gs

    term_list = HAMILTONIAN_BUILDERS["TightBinding"](3, t=1.0)
    with pytest.raises(ValueError, match="[Dd]egenerate"):
        assert_nondegenerate_gs(term_list, 3)


@pytest.mark.slow
def test_spectral_gap_n10_12() -> None:
    from qft_vqe.hamiltonians import exact_spectral_gap

    for model in ALL_MODELS:
        for n in [10, 12]:
            term_list = HAMILTONIAN_BUILDERS[model](n)
            assert exact_spectral_gap(term_list, n) > 1e-9
