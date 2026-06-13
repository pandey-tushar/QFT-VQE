from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize

SUPPORTED_OPTIMIZERS: list[str] = ["COBYLA", "SPSA", "L_BFGS_B"]

# Fixed SPSA random seed: reproducible perturbations, independent of init-param seed.
_SPSA_SEED = 42


@dataclass
class OptResult:
    final_energy: float
    convergence: list[float] = field(default_factory=list)
    n_steps: int = 0
    wall_time_s: float = 0.0


def run_optimization(
    circuit,
    init_params: np.ndarray,
    optimizer_name: str,
    max_iter: int,
) -> OptResult:
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name!r}")

    t0 = time.time()
    if optimizer_name == "SPSA":
        result = _run_spsa(circuit, init_params.copy(), min(max_iter, 150))
    elif optimizer_name == "L_BFGS_B":
        result = _run_scipy(circuit, init_params.copy(), optimizer_name, min(max_iter, 150))
    else:
        result = _run_scipy(circuit, init_params.copy(), optimizer_name, max_iter)
    result.wall_time_s = time.time() - t0
    return result


def _run_spsa(
    circuit,
    params: np.ndarray,
    max_iter: int,
    stepsize: float = 0.05,
    perturbation: float = 0.01,
) -> OptResult:
    rng = np.random.default_rng(_SPSA_SEED)
    convergence = [float(circuit(params))]
    for _ in range(max_iter):
        delta = rng.choice([-1.0, 1.0], size=len(params))
        g_plus = float(circuit(params + perturbation * delta))
        g_minus = float(circuit(params - perturbation * delta))
        grad_est = (g_plus - g_minus) / (2.0 * perturbation * delta)
        params -= stepsize * grad_est
        convergence.append(float(circuit(params)))
    return OptResult(
        final_energy=convergence[-1],
        convergence=convergence,
        n_steps=len(convergence),
    )


def _run_scipy(
    circuit,
    params: np.ndarray,
    optimizer_name: str,
    max_iter: int,
) -> OptResult:
    """COBYLA (gradient-free) or L-BFGS-B (gradient-based) via scipy.

    L-BFGS-B consumes the exact parameter gradient via ``qml.grad``, so its
    QNode must be differentiable. Any autograd-interface QNode satisfies
    this; the supported path is ``build_qnode(..., diff_method="adjoint")``,
    which the runner sets automatically for L_BFGS_B. Lightning's adjoint
    method (Jones & Gacon, arXiv:2009.02823) returns the full gradient for a
    cost comparable to a couple of circuit evaluations — the backward sweep
    does O(n_params) inner products on a few stored statevectors — versus
    one full circuit evaluation per parameter for scipy's default finite
    differences. A non-differentiable QNode fails the probe below and raises
    ValueError with the fix hint instead of erroring deep inside autograd.
    COBYLA is unchanged: gradient-free; the ``jac=None`` it receives is
    scipy's default and is ignored by COBYLA.
    """
    scipy_method = "L-BFGS-B" if optimizer_name == "L_BFGS_B" else optimizer_name
    convergence = [float(circuit(params))]

    def callback(xk):
        convergence.append(float(circuit(xk)))

    options: dict = {"maxiter": max_iter}
    jac = None
    if scipy_method == "COBYLA":
        # scipy >= 1.16 COBYLA (PRIMA) requires maxfun >= n_params + 2 and
        # silently bumps smaller budgets, emitting a UserWarning per run.
        # Pass the bumped value explicitly: identical behavior, no warning.
        options["maxiter"] = max(max_iter, len(params) + 2)
    if scipy_method == "L-BFGS-B":
        options.update({"ftol": 1e-7, "gtol": 1e-5})
        grad_fn = qml.grad(circuit)

        def jac(x: np.ndarray) -> np.ndarray:
            return np.asarray(
                grad_fn(pnp.array(x, requires_grad=True)), dtype=float
            )

        try:  # probe once: fail loudly with a fix hint, not deep in autograd
            jac(params)
        except Exception as exc:
            raise ValueError(
                "L_BFGS_B needs a differentiable QNode: build it with "
                "build_qnode(..., diff_method='adjoint')."
            ) from exc

    res = minimize(
        circuit, params, method=scipy_method, jac=jac, options=options,
        callback=callback,
    )
    return OptResult(
        final_energy=float(res.fun),
        convergence=convergence,
        n_steps=len(convergence),
    )
