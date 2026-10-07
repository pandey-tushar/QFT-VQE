"""Shared definitions for the HPC experiment (Hadamard start vs normal start).

Models, ansatz, initialisation and optimiser settings copy the EXP-029 notebook
(qft_vqe_selfcontained_hpc_with_QUIVER.ipynb) so results are directly comparable.
"""
import numpy as np

# ---------------------------------------------------------------- problems
# Every problem is an open chain of the form
#     H = -0.5(t+d) sum X_i X_{i+1} - 0.5(t-d) sum Y_i Y_{i+1} - mu sum Z_i
# (KitaevChain after Jordan-Wigner, as in the notebook), except TFIM, which the
# notebook writes as  H = -J sum Z_i Z_{i+1} - h sum X_i.  TFIM(h) is the t=d=1,
# mu=h chain rotated by a Hadamard on every qubit, so it has the same spectrum.
PROBLEMS = (
    [("TFIM", h, None) for h in (0.5, 1.0, 1.5, 2.0, 3.0)]
    + [("KitaevChain", mu, 1.0) for mu in (0.5, 1.0, 2.0)]   # = TFIM in another basis
    + [("KitaevChain", mu, 0.5) for mu in (0.5, 1.0, 2.0)]   # genuinely different model
)
SEEDS = list(range(10))
N_LAYERS = 2
INIT_SCALE = 0.1


def pauli_terms(model, n, param, delta=None, periodic=False):
    """List of (coefficient, [(pauli, wire), ...]) for the Hamiltonian.
    periodic=True closes the chain into a ring with the bond (n-1, 0)."""
    terms = []
    bonds = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    if model == "TFIM":
        for i, j in bonds:
            terms.append((-1.0, [("Z", i), ("Z", j)]))
        for i in range(n):
            terms.append((-param, [("X", i)]))
    elif model == "KitaevChain":
        t, d, mu = 1.0, delta, param
        for i, j in bonds:
            terms.append((-0.5 * (t + d), [("X", i), ("X", j)]))
            if abs(t - d) > 0:
                terms.append((-0.5 * (t - d), [("Y", i), ("Y", j)]))
        for i in range(n):
            terms.append((-mu, [("Z", i)]))
    else:
        raise ValueError(model)
    return terms


def exact_energy(model, n, param, delta=None):
    """Exact ground energy from the free-fermion (Majorana) solution; any n."""
    if model == "TFIM":
        t, d, mu = 1.0, 1.0, param
    else:
        t, d, mu = 1.0, delta, param
    A = np.zeros((2 * n, 2 * n))

    def add(a, b, c):
        A[a, b] += 2 * c
        A[b, a] -= 2 * c

    for j in range(n):
        add(2 * j, 2 * j + 1, mu)
    for j in range(n - 1):
        add(2 * j + 1, 2 * j + 2, 0.5 * (t + d))
        add(2 * j, 2 * j + 3, -0.5 * (t - d))
    return float(-0.25 * np.abs(np.linalg.eigvalsh(1j * A)).sum())


def _pfaffian_sign(A, tol=1e-10):
    """Sign of the Pfaffian of a real antisymmetric matrix (0 if singular), via the real
    Schur form A = Z T Z^T: Pf(A) = det(Z) * prod of the 2x2 block entries T[i, i+1]."""
    from scipy.linalg import schur
    T, Zm = schur(A, output="real")
    sign, i, m = np.sign(np.linalg.det(Zm)), 0, A.shape[0]
    while i < m:
        if i + 1 < m and abs(T[i + 1, i]) > tol:
            sign *= np.sign(T[i, i + 1]); i += 2
        else:
            return 0.0
    return float(sign)


def exact_energy_ring(model, n, param, delta=None):
    """Exact ground energy of the closed chain (ring), any n.

    After Jordan-Wigner the ring bond carries the fermion parity P = prod Z: in the sector
    P = p the fermions obey gamma_{2n+r} = -p gamma_r (p = +1: antiperiodic). For each sector
    we build the quadratic Hamiltonian, find its ground-state parity from the sign of the
    Pfaffian, and take the lowest state of the matching parity (the ground state, or the
    ground state plus the smallest quasiparticle energy). The answer is the lower sector.
    """
    if model == "TFIM":
        a, b, mu = 1.0, 0.0, param            # TFIM(h) = Hadamard-rotated -XX - h Z ring
    else:
        a, b, mu = 0.5 * (1.0 + delta), 0.5 * (1.0 - delta), param
    best = np.inf
    for p in (+1, -1):
        s = -p
        A = np.zeros((2 * n, 2 * n))

        def add(i, j, c):
            A[i, j] += 2 * c
            A[j, i] -= 2 * c

        for j in range(n):
            add(2 * j, 2 * j + 1, mu)
        for j in range(n - 1):
            add(2 * j + 1, 2 * j + 2, a)
            add(2 * j, 2 * j + 3, -b)
        add(2 * n - 1, 0, s * a)
        add(2 * n - 2, 1, -s * b)
        lam = np.linalg.eigvalsh(1j * A)
        e_gs = -0.25 * np.abs(lam).sum()
        eps_min = float(np.min(np.abs(lam)))
        par = _pfaffian_sign(A)
        e_p = e_gs if (par == p or par == 0.0) else e_gs + eps_min
        best = min(best, e_p)
    return float(best)


def n_params(n):
    return (N_LAYERS + 1) * n


def initial_point(n, seed):
    """Same rule as the notebook: uniform(-pi, pi) * 0.1 from default_rng(seed)."""
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, size=n_params(n)) * INIT_SCALE


def problem_label(model, param, delta):
    if model == "TFIM":
        return f"TFIM h={param:g}"
    return f"Kitaev d={delta:g} mu={param:g}"


def run_key(stage, model, param, delta, n, arm, seed, max_iter):
    d = "na" if delta is None else f"{delta:g}"
    return f"{stage}|{model}|p{param:g}|d{d}|n{n}|{arm}|s{seed}|it{max_iter}"


RESULT_FIELDS = [
    "run_key", "stage", "simulator", "model", "param", "delta", "n_qubits", "arm",
    "seed", "max_iter", "n_params", "E_init", "final_energy", "exact_energy",
    "abs_error", "rel_error_pct", "n_iter", "n_fev", "hit_cap", "opt_message",
    "wall_time_s", "versions",
]
