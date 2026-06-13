from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize

SUPPORTED_OPTIMIZERS: list[str] = ["COBYLA", "SPSA", "L_BFGS_B", "QUIVER"]


@dataclass
class OptResult:
    final_energy: float
    convergence: list[float] = field(default_factory=list)
    n_steps: int = 0
    wall_time_s: float = 0.0
    final_params: np.ndarray | None = None


def run_optimization(
    circuit,
    init_params: np.ndarray,
    optimizer_name: str,
    max_iter: int,
    seed: int = 0,
    shots: int | None = None,
) -> OptResult:
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name!r}")

    t0 = time.time()
    if optimizer_name == "SPSA":
        result = _run_spsa(circuit, init_params.copy(), min(max_iter, 150), seed)
    elif optimizer_name == "L_BFGS_B":
        result = _run_scipy(
            circuit, init_params.copy(), optimizer_name, min(max_iter, 150),
            analytic_grad=(shots is None),
        )
    elif optimizer_name == "QUIVER":
        # No 150 cap (unlike SPSA/L_BFGS_B): QUIVER is Adam-based and keeps
        # converging past 150 steps, so it honours the configured max_iter in
        # full. SPSA's cap reflects constant-gain saturation; QUIVER has no
        # such plateau, and capping it silently under-trains the optimizer.
        result = _run_quiver(circuit, init_params.copy(), max_iter, seed)
    else:
        result = _run_scipy(circuit, init_params.copy(), optimizer_name, max_iter)
    result.wall_time_s = time.time() - t0
    return result


def _run_spsa(
    circuit,
    params: np.ndarray,
    max_iter: int,
    seed: int,
    stepsize: float = 0.05,
    perturbation: float = 0.01,
) -> OptResult:
    """SPSA with constant gains. Seeded per run; reports the best iterate.

    Central-difference gradient estimate from one random +-1 perturbation per
    step (2 evals) plus one eval to track the iterate (3 evals/step). Gains are
    constant (no decaying Spall schedule), so the iterate does not settle at the
    optimum -- it random-walks in a neighbourhood. Hence ``final_energy`` /
    ``final_params`` report the *best* iterate visited, not the last. ``seed``
    drives the perturbation directions (per-run, consistent with QUIVER).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(params, dtype=float)
    f0 = float(circuit(x))
    convergence = [f0]
    best_x, best_f = x.copy(), f0
    for _ in range(max_iter):
        delta = rng.choice([-1.0, 1.0], size=len(x))
        g_plus = float(circuit(x + perturbation * delta))
        g_minus = float(circuit(x - perturbation * delta))
        grad_est = (g_plus - g_minus) / (2.0 * perturbation * delta)
        x = x - stepsize * grad_est
        fx = float(circuit(x))
        convergence.append(fx)
        if fx < best_f:
            best_x, best_f = x.copy(), fx
    return OptResult(
        final_energy=best_f,
        convergence=convergence,
        n_steps=len(convergence),
        final_params=best_x,
    )


def _run_quiver(
    circuit,
    params: np.ndarray,
    max_iter: int,
    seed: int,
    eps: float = 0.1,
    lr: float = 0.1,
    alpha: float = 1.0,
    tau2: float = 1e-3,
    warmup: int = 5,
    beta: float = 0.9,
    V0: int = 4,
    b1: float = 0.9,
    b2: float = 0.999,
    adam_eps: float = 1e-8,
    Vmin: int = 2,
    Vmax: int | None = None,
    r_dn: float = 0.7,
    r_up: float = 1.5,
) -> OptResult:
    """QUIVER (Coyle et al., arXiv:2606.09734): forward-gradient + Adam with
    adaptive number of random directions V.

    Estimates the gradient from V random +-1 central finite-difference directional
    derivatives, feeds it to Adam, and after `warmup` steps re-derives V from a
    running estimate of the gradient *magnitude* g2_ema = <||grad||^2>:
    V* = (N - 1 + alpha) * g2_ema / tau2, clipped to [r_dn*V, r_up*V] and
    [Vmin, Vmax]. Gradient-free (no parameter-shift); costs 2*V circuit
    evaluations per step. Seeded for reproducible directions.

    NB: the paper additionally adapts the shots-per-direction M from the
    gradient-noise variance under a joint (V, M) shot budget. That lever is
    omitted here on purpose: evaluation is exact or at a fixed shot count (the
    runner's `shots`/`shots_sweep` treats the shot budget as an independent
    variable), so no noise-variance estimate is tracked.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(params, dtype=float)
    N = len(x)
    f = lambda vv: float(circuit(np.asarray(vv)))

    Vmax_ = N if Vmax is None else Vmax
    V = min(max(int(V0), Vmin), Vmax_)
    m = np.zeros(N)
    v = np.zeros(N)
    g2_ema = None
    best_x, best_f = x.copy(), f(x)
    convergence = [best_f]
    steps = 0

    for t in range(max_iter):
        dirs = rng.choice([-1.0, 1.0], size=(V, N))
        d = np.array([
            (f(x + eps * dirs[l]) - f(x - eps * dirs[l])) / (2.0 * eps)
            for l in range(V)
        ])
        grad = (dirs * d[:, None]).mean(axis=0)
        g2 = float(grad @ grad)
        g2_ema = g2 if g2_ema is None else beta * g2_ema + (1 - beta) * g2

        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        mhat = m / (1 - b1 ** (t + 1))
        vhat = v / (1 - b2 ** (t + 1))
        x = x - lr * mhat / (np.sqrt(vhat) + adam_eps)
        steps += 1

        fx = f(x)
        convergence.append(fx)
        if fx < best_f:
            best_x, best_f = x.copy(), fx

        if t >= warmup and g2_ema > 0:
            Vstar = (N - 1 + alpha) * g2_ema / tau2
            V = int(np.clip(Vstar, max(r_dn * V, Vmin), min(r_up * V, Vmax_)))

    return OptResult(
        final_energy=best_f,
        convergence=convergence,
        n_steps=steps,
        final_params=best_x,
    )


def _run_scipy(
    circuit,
    params: np.ndarray,
    optimizer_name: str,
    max_iter: int,
    analytic_grad: bool = True,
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

    ``analytic_grad=False`` (set by the runner for L_BFGS_B under finite shots,
    where adjoint is unavailable) skips the gradient probe and leaves
    ``jac=None``, so scipy finite-differences the noisy circuit instead.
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
        if analytic_grad:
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
        # else (finite shots): jac stays None -> scipy finite-differences the
        # noisy circuit; the shot-corrupted gradient makes L-BFGS-B collapse
        # (the intended NISQ control). Adjoint is unavailable on a shot device.

    res = minimize(
        circuit, params, method=scipy_method, jac=jac, options=options,
        callback=callback,
    )
    return OptResult(
        final_energy=float(res.fun),
        convergence=convergence,
        n_steps=len(convergence),
        final_params=np.asarray(res.x),
    )
