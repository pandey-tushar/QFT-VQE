"""Optimizer rigor: Spall-correct SPSA, exact eval accounting, budget fairness,
and analytic gradients for L-BFGS-B.

The toy objective f(x) = sum((x - 1)^2) is used where a QNode is unnecessary —
``run_optimization`` only requires a callable.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from qft_vqe.ansatze import count_params
from qft_vqe.circuits import build_grad_fn, build_qnode
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS, build_pl_hamiltonian
from qft_vqe.optimizers import (
    SPSAConfig,
    _spsa_gains,
    run_optimization,
)


def _quadratic(x: np.ndarray) -> float:
    return float(np.sum((np.asarray(x) - 1.0) ** 2))


def _quadratic_grad(x: np.ndarray) -> np.ndarray:
    return 2.0 * (np.asarray(x) - 1.0)


def _tb_circuit(n: int = 4, reps: int = 1):
    term_list = HAMILTONIAN_BUILDERS["TightBinding"](n)
    H = build_pl_hamiltonian(n, term_list)
    circuit = build_qnode(n, H, "Standard", "EfficientSU2_linear", reps)
    n_params = count_params("EfficientSU2_linear", n, reps)
    return circuit, n_params


# ---------------------------------------------------------------------------
# Spall gain sequences
# ---------------------------------------------------------------------------

def test_spall_gain_formulas() -> None:
    """a_k = a/(k+1+A)^alpha, c_k = c/(k+1)^gamma with A = A_frac * K (Spall 1998)."""
    cfg = SPSAConfig(a=0.2, c=0.1, A_frac=0.1, alpha=0.602, gamma=0.101)
    K = 100
    A = cfg.A_frac * K
    for k in [0, 1, 10, 99]:
        a_k, c_k = _spsa_gains(k, K, cfg)
        np.testing.assert_allclose(a_k, cfg.a / (k + 1 + A) ** cfg.alpha, rtol=1e-12)
        np.testing.assert_allclose(c_k, cfg.c / (k + 1) ** cfg.gamma, rtol=1e-12)


def test_spsa_gains_decay() -> None:
    cfg = SPSAConfig()
    a0, c0 = _spsa_gains(0, 200, cfg)
    a100, c100 = _spsa_gains(100, 200, cfg)
    assert a100 < a0 and c100 < c0


# ---------------------------------------------------------------------------
# SPSA seeding: per-run independence and reproducibility
# ---------------------------------------------------------------------------

def test_spsa_reproducible_per_seed() -> None:
    x0 = np.zeros(4)
    r1 = run_optimization(_quadratic, x0, "SPSA", 40, eval_budget=80, seed=7)
    r2 = run_optimization(_quadratic, x0, "SPSA", 40, eval_budget=80, seed=7)
    np.testing.assert_allclose(r1.convergence, r2.convergence, rtol=1e-12)


def test_spsa_different_seeds_differ() -> None:
    x0 = np.zeros(4)
    r1 = run_optimization(_quadratic, x0, "SPSA", 40, eval_budget=80, seed=1)
    r2 = run_optimization(_quadratic, x0, "SPSA", 40, eval_budget=80, seed=2)
    assert not np.allclose(r1.convergence, r2.convergence)


# ---------------------------------------------------------------------------
# Analytic gradients (autograd/adjoint QNode)
# ---------------------------------------------------------------------------

def test_analytic_gradient_matches_finite_difference(rng) -> None:
    circuit, n_params = _tb_circuit()
    grad_fn = build_grad_fn(circuit)
    x = rng.uniform(-np.pi, np.pi, n_params)
    g_analytic = np.asarray(grad_fn(x))
    assert g_analytic.shape == (n_params,)

    eps = 1e-6
    g_fd = np.zeros(n_params)
    for i in range(n_params):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        g_fd[i] = (float(circuit(xp)) - float(circuit(xm))) / (2 * eps)
    np.testing.assert_allclose(g_analytic, g_fd, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# Eval accounting and budget enforcement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("optimizer", ["COBYLA", "SPSA", "L_BFGS_B"])
def test_budget_enforced(optimizer: str) -> None:
    budget = 50
    x0 = np.full(4, 3.0)
    grad_fn = _quadratic_grad if optimizer == "L_BFGS_B" else None
    res = run_optimization(
        _quadratic, x0, optimizer, 10_000, eval_budget=budget, seed=0, grad_fn=grad_fn
    )
    assert 0 < res.n_circuit_evals <= budget + 2
    assert res.n_grad_evals <= budget + 2
    assert len(res.eval_indices) == len(res.convergence)
    assert all(
        res.eval_indices[i] <= res.eval_indices[i + 1]
        for i in range(len(res.eval_indices) - 1)
    )


def test_spsa_eval_count_structure() -> None:
    """SPSA must spend exactly 2 evals/iteration plus one final true eval."""
    budget = 81
    res = run_optimization(_quadratic, np.zeros(3), "SPSA", 10_000, eval_budget=budget, seed=0)
    n_iters = (budget - 1) // 2
    assert res.n_circuit_evals == 2 * n_iters + 1


def test_cobyla_recording_adds_no_evals() -> None:
    """Convergence recording must not re-evaluate the objective (legacy bug).

    Reference run mirrors the implementation exactly: one initial recording
    eval + bare scipy COBYLA with the remaining budget and NO callback. Both
    runs are deterministic, so equality holds iff our callback adds no evals.
    """
    calls = {"n": 0}

    def counted(x):
        calls["n"] += 1
        return _quadratic(x)

    budget = 60
    x0 = np.full(3, 2.0)
    run_optimization(counted, x0, "COBYLA", 10_000, eval_budget=budget, seed=0)
    ours = calls["n"]

    calls["n"] = 0
    counted(x0.copy())  # the initial convergence-recording eval
    minimize(counted, x0, method="COBYLA", options={"maxiter": budget - 1})
    bare = calls["n"]
    assert ours == bare


# ---------------------------------------------------------------------------
# Convergence quality + result fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("optimizer", ["COBYLA", "L_BFGS_B"])
def test_deterministic_optimizers_solve_quadratic(optimizer: str) -> None:
    grad_fn = _quadratic_grad if optimizer == "L_BFGS_B" else None
    res = run_optimization(
        _quadratic, np.full(4, 3.0), optimizer, 500, eval_budget=500, grad_fn=grad_fn
    )
    assert res.final_energy < 1e-6


def test_spsa_approaches_minimum() -> None:
    res = run_optimization(_quadratic, np.full(4, 2.0), "SPSA", 10_000, eval_budget=600, seed=3)
    assert res.best_energy < 0.05


def test_best_fields_consistent() -> None:
    res = run_optimization(_quadratic, np.full(4, 3.0), "SPSA", 10_000, eval_budget=200, seed=0)
    assert res.best_energy <= res.final_energy + 1e-12
    assert res.best_params is not None and res.best_params.shape == (4,)
    np.testing.assert_allclose(_quadratic(res.best_params), res.best_energy, rtol=1e-12)


def test_legacy_call_signature_still_works() -> None:
    """Positional (circuit, init_params, optimizer_name, max_iter) must keep working."""
    res = run_optimization(_quadratic, np.full(3, 2.0), "COBYLA", 80)
    assert res.final_energy < 1e-4
    assert res.n_steps == len(res.convergence)
