from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

SUPPORTED_OPTIMIZERS: list[str] = ["COBYLA", "SPSA", "L_BFGS_B", "QUIVER"]

# Fixed SPSA random seed: reproducible perturbations, independent of init-param seed.
_SPSA_SEED = 42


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
) -> OptResult:
    if optimizer_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer_name!r}")

    t0 = time.time()
    if optimizer_name == "SPSA":
        result = _run_spsa(circuit, init_params.copy(), min(max_iter, 150))
    elif optimizer_name == "L_BFGS_B":
        result = _run_scipy(circuit, init_params.copy(), optimizer_name, min(max_iter, 150))
    elif optimizer_name == "QUIVER":
        result = _run_quiver(circuit, init_params.copy(), min(max_iter, 150), seed)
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
        final_params=params,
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
    derivatives, feeds it to Adam, and re-derives V from a running estimate of the
    gradient-noise variance after `warmup` steps. Gradient-free (no parameter-shift);
    costs 2*V circuit evaluations per step. Seeded for reproducible directions.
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
    s2_ema = None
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
        s2 = float(np.var(d)) if V > 1 else 0.0
        if g2_ema is None:
            g2_ema, s2_ema = g2, s2
        else:
            g2_ema = beta * g2_ema + (1 - beta) * g2
            s2_ema = beta * s2_ema + (1 - beta) * s2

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
) -> OptResult:
    scipy_method = "L-BFGS-B" if optimizer_name == "L_BFGS_B" else optimizer_name
    convergence = [float(circuit(params))]

    def callback(xk):
        convergence.append(float(circuit(xk)))

    options: dict = {"maxiter": max_iter}
    if scipy_method == "L-BFGS-B":
        options.update({"ftol": 1e-7, "gtol": 1e-5})

    res = minimize(circuit, params, method=scipy_method, options=options, callback=callback)
    return OptResult(
        final_energy=float(res.fun),
        convergence=convergence,
        n_steps=len(convergence),
        final_params=np.asarray(res.x),
    )
