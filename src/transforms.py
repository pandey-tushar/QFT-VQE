from __future__ import annotations

import numpy as np
import pennylane as qml

# -----------------------------------------------------------------------------
# Fermionic Fourier transform for open-boundary chains (DST-I Givens network)
#
# Physics (derivation-first):
#   Under Jordan-Wigner, X_i X_{i+1} + Y_i Y_{i+1} = 2 (c_i^dag c_{i+1} + h.c.)
#   for adjacent sites, so the TightBinding term list built in hamiltonians.py,
#       H = sum_i -t/2 (X_i X_{i+1} + Y_i Y_{i+1}) = -t sum_i (c_i^dag c_{i+1} + h.c.),
#   is a free-fermion hopping chain. With open boundaries its single-particle
#   eigenmodes are sine waves (k, j zero-indexed):
#       phi_k(j) = sqrt(2/(n+1)) * sin((j+1)(k+1) pi / (n+1)),
#       eps_k    = -2 t cos((k+1) pi / (n+1)),
#   i.e. the mode <-> site change of basis is the type-I discrete sine
#   transform (DST-I), NOT the qubit QFT. The exact ground state is the Slater
#   determinant filling all eps_k < 0, which for even n is the first n//2
#   modes. (Odd n has an exact zero mode -> degenerate ground state; the
#   benchmark uses even n.)
#
#   Any real orthogonal single-particle rotation W maps to a qubit circuit of
#   nearest-neighbour Givens rotations under JW (Kivlichan et al., PRL 120,
#   110501 (2018)); free-fermion "exact circuits" of this type appear in
#   Cervera-Lierta, Quantum 2, 114 (2018) and Ferris, PRL 113, 010401 (2014).
#   PennyLane's qml.SingleExcitation(phi) on adjacent wires IS the JW image of
#   the fermionic Givens rotation; a -1 diagonal sign on mode p is the phase
#   (-1)^{n_p} = PauliZ(p).
# -----------------------------------------------------------------------------


def dst_i_matrix(n: int) -> np.ndarray:
    """Type-I discrete sine transform matrix (real orthogonal, involutory).

    W[j, k] = sqrt(2/(n+1)) * sin((j+1)(k+1) pi / (n+1)).

    Column k is the k-th single-particle eigenmode of the open-boundary
    hopping chain, ordered by ascending energy eps_k = -2t cos((k+1)pi/(n+1))
    for t > 0.

    Parameters
    ----------
    n : int
        Number of sites/modes.

    Returns
    -------
    np.ndarray, shape (n, n), real orthogonal with W @ W.T = I (and W = W.T).
    """
    j = np.arange(1, n + 1)
    W = np.sqrt(2.0 / (n + 1)) * np.sin(np.outer(j, j) * np.pi / (n + 1))
    return W


def givens_decompose(
    W: np.ndarray, atol: float = 1e-12
) -> tuple[list[tuple[int, float]], np.ndarray]:
    """Decompose a real orthogonal matrix into adjacent-row Givens rotations.

    Produces rotations G_1..G_m (each acting on adjacent rows (p, p+1)) and a
    diagonal D of +-1 such that  G_m @ ... @ G_1 @ W = D, i.e.

        W = G_1^T @ ... @ G_m^T @ D.

    Each G(theta) acts on rows (p, p+1) as [[cos, sin], [-sin, cos]].

    Parameters
    ----------
    W : np.ndarray
        Real orthogonal matrix.
    atol : float
        Entries below this are treated as already zero.

    Returns
    -------
    (rotations, diag) where rotations is a list of (p, theta) in application
    order (G_1 first) and diag is the +-1 diagonal of D.

    Raises
    ------
    ValueError if W is not orthogonal (reduction fails to reach diagonal form).
    """
    V = np.array(W, dtype=float, copy=True)
    n = V.shape[0]
    rotations: list[tuple[int, float]] = []
    for col in range(n - 1):
        for row in range(n - 1, col, -1):
            b = V[row, col]
            if abs(b) <= atol:
                continue
            a = V[row - 1, col]
            theta = float(np.arctan2(b, a))
            c, s = np.cos(theta), np.sin(theta)
            G = np.array([[c, s], [-s, c]])
            V[[row - 1, row], :] = G @ V[[row - 1, row], :]
            rotations.append((row - 1, theta))
    diag = np.diag(V).copy()
    off_diag_max = float(np.max(np.abs(V - np.diag(diag)))) if n > 1 else 0.0
    if off_diag_max > 1e-9 or not np.allclose(np.abs(diag), 1.0, atol=1e-9):
        raise ValueError(
            "givens_decompose: input is not orthogonal "
            f"(residual off-diagonal {off_diag_max:.2e}, diag {diag})"
        )
    return rotations, diag


def apply_orbital_rotation(wires, W: np.ndarray) -> None:
    """Apply the JW circuit of the single-particle rotation W in-place.

    The circuit U satisfies U c_k^dag U^dag = sum_j W[j, k] c_j^dag, so acting
    on a Fock reference that occupies a set of modes it prepares the Slater
    determinant whose orbitals are the corresponding columns of W.

    Implementation: W = G_1^T ... G_m^T D (givens_decompose). Circuit blocks
    compose in reverse, so apply D first (PauliZ on -1 modes), then
    G_m^T ... G_1^T. A Givens block [[cos t, -sin t], [sin t, cos t]] on modes
    (p, p+1) is qml.SingleExcitation(-2t, wires=[p, p+1]).

    Parameters
    ----------
    wires : sequence of int
        The n qubit wires (site/mode ordering).
    W : np.ndarray
        Real orthogonal n x n single-particle rotation.
    """
    wires = list(wires)
    rotations, diag = givens_decompose(W)
    for p, d in enumerate(diag):
        if d < 0:
            qml.PauliZ(wires=wires[p])
    for p, theta in reversed(rotations):
        qml.SingleExcitation(-2.0 * theta, wires=[wires[p], wires[p + 1]])


def apply_fft_reference(wires) -> None:
    """Occupy the negative-energy DST modes: PauliX on the first n//2 wires.

    For the open-boundary hopping chain (t > 0) the modes with eps_k < 0 are
    exactly k = 0 .. n//2 - 1 (zero-indexed; even n), so this reference
    followed by apply_orbital_rotation(wires, dst_i_matrix(n)) prepares the
    exact TightBinding ground state with E = sum_{eps_k < 0} eps_k.

    Uses explicit PauliX gates (not qml.BasisState) so it composes safely
    after other method layers inside a QNode.
    """
    wires = list(wires)
    for w in wires[: len(wires) // 2]:
        qml.PauliX(wires=w)
