"""
quiver.py
=========

Faithful implementation of the **QUIVER** optimiser (Algorithm 1 of
"Adaptive directional gradients for parameterised quantum circuits",
arXiv:2606.09734).  This is the standard optimiser for the 2D benchmarking
campaign; use it (as an arm of the optimiser axis) in every phase.

What QUIVER is
--------------
A *forward-mode* gradient estimator + Adam.  Each epoch it:

  1. samples V random Rademacher directions v^(l) (each component +/-1),
  2. estimates the directional derivative along each by a central finite
     difference of the (shot-based) loss,
         d_l = [ L(theta + eps v^(l)) - L(theta - eps v^(l)) ] / (2 eps),
  3. reconstructs an unbiased gradient  grad ~= (1/V) sum_l d_l v^(l),
  4. takes an Adam step with that gradient,
  5. after a warmup, adapts (V, M) from EMAs of the gradient signal ghat^2 and
     the per-direction variance sigmahat^2 to minimise measurement cost:
         M* = N sigmahat^2 / (alpha ghat^2),   V* = (N-1+alpha) ghat^2 / tau^2
     each rate-limited (x0.7 .. x1.5 per step) and clamped.

It uses **no ancillas and no parameter-shift**; its cost per step is
B_t = 2 V M measurements, tracked here so the shot budget can be reported.

Honest scope
------------
QUIVER is designed to reduce *measurement cost under shot noise* on hardware.
On a **noiseless statevector** loss (exact expectation values), the shot count
M does not change the loss, so:
  * QUIVER still optimises (Adam on the forward-gradient estimate), but reaches
    only **modest precision** -- it is not a machine-precision optimiser like
    L-BFGS-B, and should NOT be expected to clear a rel_error < 1e-8 gate;
  * sigmahat^2 = Var_l(d_l) then reflects the *anisotropy* of the gradient
    across directions, not shot noise, so the M-adaptation is a cost-model
    quantity rather than a noise response.
To exercise QUIVER's actual advantage, pass a shot-based loss (``shots=M``) and
compare optimisers at a matched shot budget -- the campaign's optimiser axis.

Reference: arXiv:2606.09734, Section III.C and Algorithm 1.  Hyperparameters
(alpha, tau^2, eta, warmup, ...) are exposed and documented; they are NOT tuned
to hit any particular benchmark number.

Requires: numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class QuiverConfig:
    # --- Adam ---
    lr: float = 0.05            # eta.  Paper uses 3e-3 for large N (N>=80);
                                # larger is fine for the small PQCs here.
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    # --- forward gradient ---
    eps: float = 1e-2           # finite-difference step for directional derivs
    V0: int = 8                 # initial number of directions
    M0: int = 100               # initial shots per direction (cost model only in noiseless mode)
    # --- (V, M) adaptation (eq. 33) ---
    alpha: float = 1.0          # per-direction shot-count target (>0)
    tau2: float = 1.0           # target absolute variance of the gradient estimate (>0)
    warmup: int = 20            # T_w: hold (V, M) fixed for this many epochs
    ema_beta: float = 0.9       # beta: EMA decay for ghat^2, sigmahat^2
    r_down: float = 0.7         # multiplicative rate-limit (down)
    r_up: float = 1.5           # multiplicative rate-limit (up)
    V_min: int = 2
    V_max: Optional[int] = None  # defaults to N
    M_min: int = 1
    M_max: int = 1_000_000
    adapt_M: bool = True         # if False -> fixed-M rule (V adapts only)
    seed: int = 0


class QuiverOptimizer:
    """QUIVER joint-(V, M) optimiser (arXiv:2606.09734, Algorithm 1).

    Parameters
    ----------
    n_params : int
        Number of trainable parameters N.
    cfg : QuiverConfig
        Hyperparameters (see the dataclass).

    Use ``minimize`` for a full run, or ``step`` for a single epoch.  The loss
    callable is ``loss(theta)`` (noiseless) or ``loss(theta, shots=M)`` if you
    provide a shot-based estimator.
    """

    def __init__(self, n_params: int, cfg: Optional[QuiverConfig] = None):
        self.N = int(n_params)
        self.cfg = cfg or QuiverConfig()
        self.V_max = self.cfg.V_max or self.N
        self.rng = np.random.default_rng(self.cfg.seed)
        # Adam state
        self._m = np.zeros(self.N)
        self._v = np.zeros(self.N)
        self._t = 0
        # adaptive state
        self.V = int(np.clip(self.cfg.V0, self.cfg.V_min, self.V_max))
        self.M = int(np.clip(self.cfg.M0, self.cfg.M_min, self.cfg.M_max))
        self.ghat2: Optional[float] = None
        self.shat2: Optional[float] = None
        self.total_shots = 0

    # ---- one epoch -------------------------------------------------------
    def step(self, theta: np.ndarray, loss: Callable) -> tuple[np.ndarray, float]:
        """Advance one epoch; return (new_theta, loss_at_new_theta)."""
        c = self.cfg
        supports_shots = _accepts_shots(loss)

        def L(x):
            return float(loss(x, shots=self.M)) if supports_shots else float(loss(x))

        # 1-3: forward gradient from V Rademacher directional derivatives
        ds = np.empty(self.V)
        grad = np.zeros(self.N)
        for l in range(self.V):
            v = self.rng.choice((-1.0, 1.0), size=self.N)       # Rademacher
            d = (L(theta + c.eps * v) - L(theta - c.eps * v)) / (2.0 * c.eps)
            ds[l] = d
            grad += d * v
        grad /= self.V
        self.total_shots += 2 * self.V * self.M                 # B_t = 2 V M

        g2 = float(grad @ grad)                                 # ||grad||^2
        s2 = float(np.var(ds)) if self.V > 1 else 0.0           # Var_l(d_l)

        # EMAs
        if self.ghat2 is None:
            self.ghat2, self.shat2 = g2, s2
        else:
            self.ghat2 = c.ema_beta * self.ghat2 + (1 - c.ema_beta) * g2
            self.shat2 = c.ema_beta * self.shat2 + (1 - c.ema_beta) * s2

        # Adam update
        self._t += 1
        self._m = c.beta1 * self._m + (1 - c.beta1) * grad
        self._v = c.beta2 * self._v + (1 - c.beta2) * (grad * grad)
        mhat = self._m / (1 - c.beta1 ** self._t)
        vhat = self._v / (1 - c.beta2 ** self._t)
        theta = theta - c.lr * mhat / (np.sqrt(vhat) + c.adam_eps)

        # post-warmup (V, M) adaptation, eq. (33) with rate-limited clamps
        if self._t > c.warmup and self.ghat2 > 0:
            V_star = (self.N - 1 + c.alpha) * self.ghat2 / c.tau2
            self.V = int(round(np.clip(V_star,
                                       max(c.r_down * self.V, c.V_min),
                                       min(c.r_up * self.V, self.V_max))))
            if c.adapt_M:
                M_star = self.N * self.shat2 / (c.alpha * self.ghat2)
                self.M = int(round(np.clip(M_star,
                                           max(c.r_down * self.M, c.M_min),
                                           min(c.r_up * self.M, c.M_max))))

        return theta, L(theta)

    # ---- full run --------------------------------------------------------
    def minimize(self, loss: Callable, theta0: np.ndarray, epochs: int = 300,
                 tol: float = 0.0, log_every: int = 0):
        """Run up to ``epochs``; return dict(theta, loss, history, shots, V, M)."""
        theta = np.array(theta0, dtype=float)
        best_theta, best_loss = theta.copy(), np.inf
        history = []
        for t in range(epochs):
            theta, loss_t = self.step(theta, loss)
            history.append({"epoch": t, "loss": loss_t, "V": self.V, "M": self.M,
                            "shots": self.total_shots})
            if loss_t < best_loss:
                best_loss, best_theta = loss_t, theta.copy()
            if log_every and t % log_every == 0:
                print(f"  epoch {t:4d}  loss {loss_t:.8f}  V {self.V:3d}  "
                      f"M {self.M:6d}  shots {self.total_shots:,}")
            if tol and t > self.cfg.warmup and abs(history[-1]["loss"] - history[-2]["loss"]) < tol:
                break
        return {"theta": best_theta, "loss": best_loss, "history": history,
                "shots": self.total_shots, "V": self.V, "M": self.M}


def _accepts_shots(fn: Callable) -> bool:
    """True if the loss callable accepts a keyword ``shots``."""
    try:
        import inspect
        return "shots" in inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False
