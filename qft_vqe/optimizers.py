"""Classical optimizers for VQE with exact evaluation accounting.

Cost-fairness: comparing optimizers at "max_iter iterations" is misleading
because one COBYLA iteration costs 1 objective evaluation, one SPSA iteration
costs 2, and one L-BFGS-B iteration costs ~1 evaluation + 1 gradient. The
``eval_budget`` keyword therefore caps the number of *objective evaluations*
(the dominant cost; analytic-gradient calls are counted separately in
``n_grad_evals``). Without it, the legacy per-optimizer iteration caps apply
unchanged (COBYLA: ``max_iter``; SPSA / L-BFGS-B: ``min(max_iter, 150)``).
Ref: Bonet-Monroig et al., arXiv:2111.13454 (optimizer rankings change with
tuning and budget accounting).

SPSA follows Spall, IEEE Trans. Aerosp. Electron. Syst. 34, 817 (1998):
gain sequences  a_k = a/(k+1+A)^alpha,  c_k = c/(k+1)^gamma,  A = A_frac * K.
Perturbations are drawn from a per-run RNG seeded by (stream, run seed) so
each run has an independent but exactly reproducible perturbation sequence
(the legacy implementation shared ONE fixed sequence across all runs, which
correlates results across seeds).
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

SUPPORTED_OPTIMIZERS: list[str] = ["COBYLA", "SPSA", "L_BFGS_B"]

# Stream constant mixed with the per-run seed: default_rng([_SPSA_STREAM, seed]).
_SPSA_STREAM = 42

# Legacy iteration cap applied when no eval_budget is given (back-compat).
_LEGACY_ITER_CAP = 150


@dataclass(frozen=True)
class SPSAConfig:
    """Spall-1998 SPSA hyperparameters.

    a, c are the gain numerators; alpha, gamma the decay exponents (Spall's
    recommended 0.602 / 0.101); A = A_frac * K stabilizes early iterations.
    """

    a: float = 0.2
    c: float = 0.1
    A_frac: float = 0.1
    alpha: float = 0.602
    gamma: float = 0.101


@dataclass(frozen=True)
class LBFGSConfig:
    """scipy L-BFGS-B tolerances (tightened vs scipy defaults for statevector sims)."""

    ftol: float = 1e-9
    gtol: float = 1e-6


def _spsa_gains(k: int, K: int, cfg: SPSAConfig) -> tuple[float, float]:
    """Gain pair (a_k, c_k) at iteration k out of K total iterations."""
    A = cfg.A_frac * K
    a_k = cfg.a / (k + 1 + A) ** cfg.alpha
    c_k = cfg.c / (k + 1) ** cfg.gamma
    return a_k, c_k


@dataclass
class OptResult:
    """Outcome of one optimization run.

    ``convergence`` holds recorded energies (one per iteration; for SPSA the
    per-iteration proxy (E+ + E-)/2 plus a final true evaluation), and
    ``eval_indices`` the cumulative objective-eval count at each record, so
    energy-vs-cost curves can be reconstructed exactly.
    """

    final_energy: float
    convergence: list[float] = field(default_factory=list)
    n_steps: int = 0
    wall_time_s: float = 0.0
    best_energy: float = float("nan")
    best_params: np.ndarray | None = None
    n_circuit_evals: int = 0
    n_grad_evals: int = 0
    eval_indices: list[int] = field(default_factory=list)


class _CountingObjective:
    """Objective wrapper: counts evaluations, tracks the best point evaluated.

    "Best" is over every evaluated point, including SPSA's perturbed points —
    those are true energies of reachable parameter settings.
    """

    def __init__(self, fn: Callable[[np.ndarray], float]):
        self._fn = fn
        self.n_evals = 0
        self.n_grad_evals = 0
        self.last_energy = float("nan")
        self.best_energy = float("inf")
        self.best_params: np.ndarray | None = None

    def __call__(self, x: np.ndarray) -> float:
        self.n_evals += 1
        e = float(self._fn(x))
        self.last_energy = e
        if e < self.best_energy:
            self.best_energy = e
            self.best_params = np.array(x, dtype=float, copy=True)
        return e

    def wrap_grad(self, grad_fn: Callable) -> Callable[[np.ndarray], np.ndarray]:
        def counted_grad(x: np.ndarray) -> np.ndarray:
            self.n_grad_evals += 1
            return np.asarray(grad_fn(x), dtype=float)

        return counted_grad


def run_optimization(
    circuit: Callable[[np.ndarray], float],
    init_params: np.ndarray,
    optimizer_name: str,
    max_iter: int,
    *,
    grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    eval_budget: int | None = None,
    seed: int | None = None,
    opt_params: dict | None = None,
) -> OptResult:
    """Minimize ``circuit(params)`` with the named optimizer.

    Parameters
    ----------
    circuit : callable
        Objective; returns a float energy.
    init_params : np.ndarray
        Starting parameters.
    optimizer_name : {"COBYLA", "SPSA", "L_BFGS_B"}
    max_iter : int
        Legacy iteration cap; used only when ``eval_budget`` is None.
    grad_fn : callable, optional
        Analytic gradient (used by L-BFGS-B; ignored by gradient-free methods).
    eval_budget : int, optional
        Cap on objective evaluations — the cost-fair comparison knob.
    seed : int, optional
        Per-run seed for SPSA perturbations (mixed with the stream constant).
    opt_params : dict, optional
        Hyperparameter overrides for :class:`SPSAConfig` / :class:`LBFGSConfig`.

    Failure modes: raises ``ValueError`` for unknown optimizer names; SPSA with
    a budget < 3 performs zero iterations and returns the initial point.
    """
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name!r}")
    overrides = dict(opt_params or {})

    obj = _CountingObjective(circuit)
    t0 = time.time()
    if optimizer_name == "SPSA":
        cfg = SPSAConfig(**overrides)
        result = _run_spsa(obj, np.array(init_params, dtype=float), max_iter,
                           eval_budget, seed, cfg)
    else:
        cfg_lb = LBFGSConfig(**overrides) if optimizer_name == "L_BFGS_B" else LBFGSConfig()
        result = _run_scipy(obj, np.array(init_params, dtype=float), optimizer_name,
                            max_iter, eval_budget, grad_fn, cfg_lb)
    result.wall_time_s = time.time() - t0
    result.best_energy = obj.best_energy
    result.best_params = obj.best_params
    result.n_circuit_evals = obj.n_evals
    result.n_grad_evals = obj.n_grad_evals
    return result


def _run_spsa(
    obj: _CountingObjective,
    params: np.ndarray,
    max_iter: int,
    eval_budget: int | None,
    seed: int | None,
    cfg: SPSAConfig,
) -> OptResult:
    """SPSA with Spall gain decay; 2 objective evals per iteration + 1 final.

    The gradient estimator uses delta_i in {-1, +1}, so 1/delta_i = delta_i and
        g_hat = (E(x + c_k d) - E(x - c_k d)) / (2 c_k) * d.
    """
    if eval_budget is not None:
        n_iters = max(0, (eval_budget - 1) // 2)
    else:
        n_iters = min(max_iter, _LEGACY_ITER_CAP)

    seed_seq = [_SPSA_STREAM] if seed is None else [_SPSA_STREAM, seed]
    rng = np.random.default_rng(seed_seq)

    convergence: list[float] = []
    eval_indices: list[int] = []
    for k in range(n_iters):
        a_k, c_k = _spsa_gains(k, n_iters, cfg)
        delta = rng.choice([-1.0, 1.0], size=len(params))
        e_plus = obj(params + c_k * delta)
        e_minus = obj(params - c_k * delta)
        grad_est = (e_plus - e_minus) / (2.0 * c_k) * delta
        params = params - a_k * grad_est
        convergence.append(0.5 * (e_plus + e_minus))  # proxy: no extra eval
        eval_indices.append(obj.n_evals)

    final = obj(params)  # one true evaluation at the final iterate
    convergence.append(final)
    eval_indices.append(obj.n_evals)
    return OptResult(
        final_energy=final,
        convergence=convergence,
        n_steps=len(convergence),
        eval_indices=eval_indices,
    )


def _run_scipy(
    obj: _CountingObjective,
    params: np.ndarray,
    optimizer_name: str,
    max_iter: int,
    eval_budget: int | None,
    grad_fn: Callable | None,
    lbfgs_cfg: LBFGSConfig,
) -> OptResult:
    """COBYLA / L-BFGS-B via scipy.

    Budget mapping: one evaluation is spent up front to record the initial
    energy; COBYLA's ``maxiter`` counts function evaluations, and L-BFGS-B is
    capped via ``maxfun``, so both respect ``eval_budget`` exactly. The
    convergence callback reads the cached last energy — it never re-evaluates
    (the legacy implementation paid one extra evaluation per iteration here).
    """
    scipy_method = "L-BFGS-B" if optimizer_name == "L_BFGS_B" else optimizer_name
    convergence = [obj(params)]
    eval_indices = [obj.n_evals]

    def callback(*_args, **_kwargs) -> None:
        convergence.append(obj.last_energy)
        eval_indices.append(obj.n_evals)

    options: dict = {}
    jac = obj.wrap_grad(grad_fn) if grad_fn is not None else None
    if scipy_method == "L-BFGS-B":
        options.update({"ftol": lbfgs_cfg.ftol, "gtol": lbfgs_cfg.gtol})
        if eval_budget is not None:
            options["maxfun"] = max(1, eval_budget - 1)
            options["maxiter"] = max_iter
        else:
            options["maxiter"] = min(max_iter, _LEGACY_ITER_CAP)
    else:  # COBYLA: scipy's maxiter == max function evaluations
        options["maxiter"] = max(1, eval_budget - 1) if eval_budget is not None else max_iter

    res = minimize(obj, params, method=scipy_method, jac=jac,
                   options=options, callback=callback)
    return OptResult(
        final_energy=float(res.fun),
        convergence=convergence,
        n_steps=len(convergence),
        eval_indices=eval_indices,
    )
