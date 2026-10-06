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


def pauli_terms(model, n, param, delta=None):
    """List of (coefficient, [(pauli, wire), ...]) for the Hamiltonian."""
    terms = []
    if model == "TFIM":
        for i in range(n - 1):
            terms.append((-1.0, [("Z", i), ("Z", i + 1)]))
        for i in range(n):
            terms.append((-param, [("X", i)]))
    elif model == "KitaevChain":
        t, d, mu = 1.0, delta, param
        for i in range(n - 1):
            terms.append((-0.5 * (t + d), [("X", i), ("X", i + 1)]))
            if abs(t - d) > 0:
                terms.append((-0.5 * (t - d), [("Y", i), ("Y", i + 1)]))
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
