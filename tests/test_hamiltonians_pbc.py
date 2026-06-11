"""Periodic-boundary-condition variants (finding F10).

PBC is defined at the SPIN level (wraparound Pauli bond), giving exact
translational invariance — the property the QFT hypothesis needs. Note the
spin-PBC chain is NOT the fermion-PBC chain globally: Jordan-Wigner gives the
boundary hopping an extra fermion-parity sign, so the free-fermion solution
splits into parity sectors (Lieb, Schultz, Mattis 1961):

  * even-N_f sector  -> effectively ANTIperiodic fermions, k in (2m+1) pi/n
  * odd-N_f  sector  -> periodic fermions,               k in 2 pi m/n

with eps(k) = -2t cos k, and the occupation's particle-number parity must
match the sector. The ground energy is the minimum over both sectors — the
test implements exactly this and dense ED arbitrates the convention.
"""
from __future__ import annotations

import numpy as np
import pytest

from qft_vqe.hamiltonians import (
    HAMILTONIAN_BUILDERS,
    exact_ground_state_energy,
)
from tests.conftest import term_list_to_dense

ALL_MODELS = ["TightBinding", "HeisenbergXXX", "XYModel", "XXZModel", "TransverseIsing_h3"]


def _cyclic_shift_matrix(n: int) -> np.ndarray:
    """Permutation operator T: site j -> j+1 (mod n) on the 2^n-dim Hilbert space."""
    dim = 2**n
    T = np.zeros((dim, dim))
    for x in range(dim):
        bits = [(x >> (n - 1 - i)) & 1 for i in range(n)]
        shifted = [bits[-1]] + bits[:-1]
        y = 0
        for b in shifted:
            y = (y << 1) | b
        T[y, x] = 1.0
    return T


@pytest.mark.parametrize("model", ALL_MODELS)
@pytest.mark.parametrize("n", [4, 6])
def test_pbc_is_translation_invariant(model: str, n: int) -> None:
    term_list = HAMILTONIAN_BUILDERS[model](n, boundary="pbc")
    H = term_list_to_dense(term_list)
    T = _cyclic_shift_matrix(n)
    np.testing.assert_allclose(H @ T, T @ H, atol=1e-12)


@pytest.mark.parametrize("model", ALL_MODELS)
def test_obc_is_not_translation_invariant(model: str) -> None:
    n = 4
    term_list = HAMILTONIAN_BUILDERS[model](n)  # default obc
    H = term_list_to_dense(term_list)
    T = _cyclic_shift_matrix(n)
    assert np.max(np.abs(H @ T - T @ H)) > 1e-6


@pytest.mark.parametrize("model", ALL_MODELS)
@pytest.mark.parametrize("n", [4, 6])
def test_pbc_hermitian_and_more_bonds(model: str, n: int) -> None:
    obc = HAMILTONIAN_BUILDERS[model](n)
    pbc = HAMILTONIAN_BUILDERS[model](n, boundary="pbc")
    H = term_list_to_dense(pbc)
    np.testing.assert_allclose(H, H.conj().T, atol=1e-12)
    assert len(pbc) > len(obc)  # the wraparound bond was added


def _tb_pbc_sector_energy(n: int, t: float) -> float:
    """Min over JW parity sectors of the filled-Fermi-sea energy (see module docstring)."""
    best = np.inf
    for parity, ks in (
        (0, (2 * np.arange(n) + 1) * np.pi / n),  # even N_f -> antiperiodic
        (1, 2 * np.arange(n) * np.pi / n),        # odd  N_f -> periodic
    ):
        eps = np.sort(-2.0 * t * np.cos(ks))
        occ = eps < -1e-12
        e = eps[occ].sum()
        n_f = int(occ.sum())
        if n_f % 2 != parity:
            # flip the cheapest mode to satisfy the sector's number parity
            zero_modes = np.abs(eps) <= 1e-12
            if zero_modes.any():
                pass  # occupy a zero mode for free
            else:
                add_cost = eps[~occ].min() if (~occ).any() else np.inf
                remove_cost = -eps[occ].max() if occ.any() else np.inf
                e += min(add_cost, remove_cost)
        best = min(best, float(e))
    return best


@pytest.mark.parametrize("n", [4, 6, 8])
def test_tb_pbc_matches_sector_formula(n: int) -> None:
    t = 1.0
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n, t=t, boundary="pbc")
    e_ed = exact_ground_state_energy(term_list, n)
    np.testing.assert_allclose(e_ed, _tb_pbc_sector_energy(n, t), rtol=1e-10)


def test_pbc_n2_has_no_duplicate_bond() -> None:
    """n=2 wraparound would duplicate the (0,1) bond; convention: skip it."""
    obc = HAMILTONIAN_BUILDERS["TightBinding"](2)
    pbc = HAMILTONIAN_BUILDERS["TightBinding"](2, boundary="pbc")
    assert len(obc) == len(pbc)


def test_transverse_ising_alias() -> None:
    """'TransverseIsing' is the canonical name; '_h3' kept as deprecated alias."""
    assert "TransverseIsing" in HAMILTONIAN_BUILDERS
    a = HAMILTONIAN_BUILDERS["TransverseIsing"](4, J=1.0, h=2.0)
    b = HAMILTONIAN_BUILDERS["TransverseIsing_h3"](4, J=1.0, h=2.0)
    assert a == b


def test_invalid_boundary_raises() -> None:
    with pytest.raises(ValueError, match="boundary"):
        HAMILTONIAN_BUILDERS["TightBinding"](4, boundary="moebius")
