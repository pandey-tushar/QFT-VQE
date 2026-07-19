"""
hubbard_sweep_2d.py
===================

Phase-1 *exploratory* probe (see ../PLAN.md, Phase 1 / RQ1, RQ4):
does FFFT preprocessing help a **shallow, fixed-depth** VQE on the 2D
Fermi-Hubbard model at small U/t, and does that advantage fade as U grows?

This is a SMALL, HONEST look, not a publication result.  It runs after Phase 0
has passed (../code/phase0_tightbinding_vqe.py).

DESIGN (fixed up front, identical across arms -- PLAN.md methodology)
--------------------------------------------------------------------
* Model: 2x2 Fermi-Hubbard, periodic, spinful (8 qubits = 2 per site).
      H = -t sum_<ij>,s (c_is^dag c_js + h.c.)
          + U sum_i (n_i.up - 1/2)(n_i.down - 1/2)
  The particle-hole-symmetric interaction makes half-filling (N=4) the exact
  ground state, so the exact energy is min eig(H) with no chemical-potential
  bookkeeping.
* Sweep: U/t in {0, 1, 2, 4}, t = 1.
* Ansatz: Hamiltonian Variational Ansatz, Wecker/Hastings/Troyer PRA 92,
  042303 (2015): L layers of  exp(-i phi_l H_int) exp(-i theta_l H_hop),
  L = 2  ->  4 variational parameters.  DELIBERATELY SHALLOW: a deep ansatz
  reaches the exact energy for every U and would erase any U-dependence.
* Reference: a fixed half-filling product state |1111 0000> (modes 0-3
  occupied), the SAME in both arms.
* Arms:
      none : HVA(theta, phi) |ref>
      ffft : HVA(theta, phi) . FFFT . |ref>   (FFFT per spin sector)
* Optimiser: L-BFGS-B, IDENTICAL settings in both arms; 3 seeds; best kept.
* Metrics (per U): rel_error = |E_vqe - E0| / |E0| for each arm, and the
      FFFT advantage = rel_error(none) - rel_error(ffft)   (>0 => FFFT helps).

Engine: exact statevector (NumPy) -- equivalent to a noiseless default.qubit
run, but avoids the O(2^N)-gate decomposition that makes the dense FFFT and
state-prep slow to differentiate on the simulator at 8+ qubits.  H_hop is
diagonalised once so each ansatz layer is a fast phase multiply.

HONEST CAVEATS (read before quoting any number)
-----------------------------------------------
* The magnitude of any "advantage" depends on L, the reference state, and the
  seed budget; only the *qualitative trend vs U* is the object of interest.
* A single seed is an anecdote; we take the best of 3 and also print the spread.
* At U=0 the model is free fermions, so FFFT is expected to help most; the
  scientific question is whether the gap to the "none" arm shrinks with U.

Requires: numpy, scipy.
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import minimize


# ---- fermions -------------------------------------------------------------
def jw_annihilation(N):
    I = np.eye(2); Z = np.diag([1.0, -1.0]); sm = np.array([[0.0, 1.0], [0.0, 0.0]])
    ops = []
    for i in range(N):
        mats = [Z] * i + [sm] + [I] * (N - i - 1)
        M = mats[0]
        for m in mats[1:]:
            M = np.kron(M, m)
        ops.append(M)
    return ops


def tb_hopping(Lx, Ly, t=1.0):
    N = Lx * Ly; idx = lambda x, y: x * Ly + y; T = np.zeros((N, N))
    for x in range(Lx):
        for y in range(Ly):
            i = idx(x, y)
            for dx, dy in ((1, 0), (0, 1)):
                j = idx((x + dx) % Lx, (y + dy) % Ly)
                if i == j:
                    continue
                T[i, j] += -t; T[j, i] += -t
    return T


def dft(L):
    return np.array([[np.exp(2j * np.pi * k * x / L) for x in range(L)] for k in range(L)]) / np.sqrt(L)


def build(Lx=2, Ly=2, t=1.0):
    """Return H_hop, H_int (dense, spinful), FFFT unitary, reference index, n_sites."""
    ns = Lx * Ly            # sites
    N = 2 * ns              # spin-orbitals (qubits); mode = 2*site + spin
    c = jw_annihilation(N)
    n = [c[m].conj().T @ c[m] for m in range(N)]
    T = tb_hopping(Lx, Ly, t)

    # kinetic: block-diagonal in spin
    H_hop = np.zeros((2 ** N, 2 ** N), dtype=complex)
    for s in (0, 1):
        for i in range(ns):
            for j in range(ns):
                if abs(T[i, j]) > 1e-14:
                    H_hop += T[i, j] * (c[2 * i + s].conj().T @ c[2 * j + s])

    # particle-hole-symmetric interaction (unit U); half-filling is the GS
    H_int = np.zeros((2 ** N, 2 ** N), dtype=complex)
    half = np.eye(2 ** N)
    for i in range(ns):
        H_int += (n[2 * i] - 0.5 * half) @ (n[2 * i + 1] - 0.5 * half)

    # FFFT per spin sector: single-particle 8x8 U applying F_x (x) F_y to each spin
    U1 = np.kron(dft(Lx), dft(Ly))                 # ns x ns
    U8 = np.zeros((N, N), dtype=complex)
    for s in (0, 1):
        for i in range(ns):
            for j in range(ns):
                U8[2 * i + s, 2 * j + s] = U1[i, j]
    K = logm(U8.conj().T)
    G = np.zeros((2 ** N, 2 ** N), dtype=complex)
    for a in range(N):
        for b in range(N):
            if abs(K[a, b]) > 1e-14:
                G += K[a, b] * (c[a].conj().T @ c[b])
    FFFT = expm(G)

    ref_idx = int("1" * 4 + "0" * (N - 4), 2)      # |1111 0000>, N=4 (half filling)
    return H_hop, H_int, FFFT, ref_idx, ns


def vqe(H_hop, H_int, FFFT, ref_idx, U, arm, L=2, seeds=(0, 1, 2), max_iter=400):
    dim = H_hop.shape[0]
    Hfull = H_hop + U * H_int
    E0 = float(np.linalg.eigvalsh(Hfull).min().real)

    # diagonalise the (U-independent) pieces once -> fast layer application
    wh, Vh = np.linalg.eigh(H_hop)
    d_int = np.real(np.diag(H_int))                 # H_int is diagonal in occ. basis

    ref = np.zeros(dim, dtype=complex); ref[ref_idx] = 1.0
    psi0 = FFFT @ ref if arm == "ffft" else ref

    def apply(params):
        psi = psi0.copy()
        for l in range(L):
            th, ph = params[2 * l], params[2 * l + 1]
            psi = Vh @ (np.exp(-1j * th * wh) * (Vh.conj().T @ psi))  # exp(-i th H_hop)
            psi = np.exp(-1j * ph * d_int) * psi                     # exp(-i ph H_int)
        return psi

    def energy(params):
        psi = apply(params)
        return float(np.real(psi.conj() @ (Hfull @ psi)))

    best, spread = np.inf, []
    for s in seeds:
        rng = np.random.default_rng(s)
        p0 = rng.uniform(-0.3, 0.3, 2 * L)
        res = minimize(energy, p0, method="L-BFGS-B",
                       options={"maxiter": max_iter, "ftol": 1e-14})
        spread.append(res.fun)
        best = min(best, res.fun)
    rel = abs(best - E0) / abs(E0) if abs(E0) > 1e-12 else abs(best - E0)
    return E0, float(best), rel, (max(spread) - min(spread))


def main():
    H_hop, H_int, FFFT, ref_idx, ns = build(2, 2)
    Us = [0.0, 1.0, 2.0, 4.0]
    out = os.path.join(os.path.dirname(__file__), "..", "results", "phase1_hubbard_2x2.csv")

    print("=" * 78)
    print("Phase 1 (exploratory): 2x2 Fermi-Hubbard, shallow HVA (L=2), 3 seeds")
    print("advantage = rel_err(none) - rel_err(ffft)   (>0 => FFFT preprocessing helps)")
    print("=" * 78)
    print(f"{'U/t':>5}{'E0':>12}{'rel_none':>12}{'rel_ffft':>12}{'advantage':>12}{'seed_spread':>13}")
    print("-" * 78)
    rows = []
    for U in Us:
        E0, En, rn, spn = vqe(H_hop, H_int, FFFT, ref_idx, U, "none")
        _, Ef, rf, spf = vqe(H_hop, H_int, FFFT, ref_idx, U, "ffft")
        adv = rn - rf
        print(f"{U:>5.1f}{E0:>12.5f}{rn:>12.2e}{rf:>12.2e}{adv:>+12.2e}"
              f"{max(spn, spf):>13.1e}")
        rows.append({"U_over_t": U, "E0": E0, "rel_none": rn, "rel_ffft": rf,
                     "advantage": adv, "seed_spread": max(spn, spf)})
    print("-" * 78)
    print("Read the CAVEATS in the module docstring before quoting these numbers.")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    main()
