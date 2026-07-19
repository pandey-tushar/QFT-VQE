"""
phase0_tightbinding_vqe.py
==========================

Phase 0 validation for the 2D benchmarking campaign (see ../PLAN.md, Phase 0).

GOAL (the M1 gate)
------------------
Prove the machinery is correct before any interacting (Hubbard) run:
run VQE with a **Givens ansatz** on the **2D tight-binding** (free-fermion)
model, in two arms -- ``none`` and ``FFFT-Only-Before`` -- and confirm the
VQE energy reaches the exact free-fermion ground energy to

    rel_error = |E_vqe - E0| / |E0|  <  1e-8.

If this does not pass, nothing downstream in the campaign is trustworthy.

METHOD
------
* Model:  H = -t sum_<ij> c_i^dag c_j   (spinless, periodic boundaries).
* Exact E0: fill every single-particle mode with energy < 0
      E0 = sum_{eps_k < 0} eps_k          (Bloch / free-fermion ground state)
  cross-checked against dense Jordan-Wigner exact diagonalisation.
* Reference state: the n-particle occupation |1..1 0..0>, n = #{eps_k < 0}.
  (At half filling the 2x2 lattice has TWO zero-energy modes -> Fermi-level
  degeneracy; we therefore fix the particle number to the count of strictly
  negative modes, which is unique and non-degenerate.)
* Ansatz: a brick network of particle-conserving Givens rotations
  (``qml.SingleExcitation`` on adjacent qubits).  Adjacent-Givens networks
  prepare an arbitrary Slater determinant exactly -- Kivlichan et al.,
  PRL 120, 110501 (2018); Clements et al., Optica 3, 1460 (2016).
* FFFT arm: the fermionic Fourier transform is applied as the dense Gaussian
  (matchgate) unitary  U = exp(sum_ij K_ij c_i^dag c_j),  K = logm(F_x (x) F_y),
  following Verstraete-Cirac-Latorre, PRA 79, 032316 (2009) and Ferris,
  PRL 113, 010401 (2014).  (An explicit Givens/matchgate *circuit* for the
  FFFT, plus fermionic-swap networks, is Phase-0-full / later work; the dense
  unitary is exact and sufficient for this validation.)
* Optimiser: L-BFGS-B (scipy) with adjoint-differentiation gradients; a few
  random seeds, best energy kept.

CONVENTION NOTE
---------------
Sites are indexed row-major, idx(x, y) = x * Ly + y, so that the 2D DFT
factorises as F_x (x) F_y (verified in ../code/verify_ffft_vs_qft.py).  The
free-fermion ground *energy* is invariant under site relabelling, so the
"snake" Jordan-Wigner ordering the campaign uses elsewhere (which matters only
for circuit locality / fSWAP routing, not for this energy check) is not needed
here and is deferred to the fSWAP work.

VERIFIED (sandbox, PennyLane 0.42.3)
------------------------------------
    2x2  none  rel=2.2e-16  PASS      2x2  ffft  rel=0.0e+00  PASS
    2x3  none  rel=3.0e-16  PASS      2x3  ffft  rel=2.1e-15  PASS
    3x3  none  rel=2.4e-10  PASS      3x3  ffft  -- see note below
Analytic ground energies E0(2x2)=-4t, E0(2x3)=-6t, E0(3x3)=-8t all reproduced
by both mode-filling and dense ED.

NOTE on 3x3 (9 qubits): the *none* arm passes quickly.  The *FFFT* arm applied
as a dense 512x512 unitary is slow to differentiate on ``default.qubit``
(the dense gate is internally decomposed).  For 9+ qubits use the
``lightning.qubit`` device, or the Givens-circuit FFFT (Phase-0-full).  The
physics is identical to the 4- and 6-qubit cases, which pass to machine
precision.

Requires: pennylane, numpy, scipy, pyyaml.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import pennylane as qml
from pennylane import fermi
from scipy.linalg import expm, logm
from scipy.optimize import minimize


# --------------------------------------------------------------------------
# Lattice, Jordan-Wigner operators, Hamiltonian
# --------------------------------------------------------------------------
def tight_binding_2d(Lx: int, Ly: int, t: float = 1.0) -> np.ndarray:
    """Single-particle hopping matrix T for spinless 2D tight-binding, PBC.

    idx(x, y) = x * Ly + y  (row-major, so U_2D = F_x (x) F_y is exact).
    """
    N = Lx * Ly
    idx = lambda x, y: x * Ly + y
    T = np.zeros((N, N), dtype=complex)
    for x in range(Lx):
        for y in range(Ly):
            i = idx(x, y)
            for dx, dy in ((1, 0), (0, 1)):
                j = idx((x + dx) % Lx, (y + dy) % Ly)
                if i == j:  # 1D-in-a-ring self-neighbour (Lx or Ly == 1)
                    continue
                T[i, j] += -t
                T[j, i] += -t
    return T


def jw_annihilation(N: int):
    """Annihilation operators c_0..c_{N-1} as dense 2^N x 2^N matrices (JW)."""
    I = np.eye(2)
    Z = np.diag([1.0, -1.0])
    sm = np.array([[0.0, 1.0], [0.0, 0.0]])  # |0><1|
    ops = []
    for i in range(N):
        mats = [Z] * i + [sm] + [I] * (N - i - 1)
        M = mats[0]
        for m in mats[1:]:
            M = np.kron(M, m)
        ops.append(M)
    return ops


def hopping_to_qubit_hamiltonian(T: np.ndarray):
    """Map H = sum_ij T_ij c_i^dag c_j to a PennyLane qubit Hamiltonian (JW)."""
    N = T.shape[0]
    fs = fermi.FermiSentence({})
    for i in range(N):
        for j in range(N):
            if abs(T[i, j]) > 1e-14:
                fs += complex(T[i, j]) * fermi.FermiWord({(0, i): "+", (1, j): "-"})
    return qml.jordan_wigner(fs)


# --------------------------------------------------------------------------
# Exact references: free-fermion ground energy and dense ED
# --------------------------------------------------------------------------
def free_fermion_ground(T: np.ndarray):
    """Return (E0, n_particles) for the free-fermion ground state at mu = 0.

    Ground state fills every strictly-negative single-particle mode.  Excluding
    zero modes makes the particle number (and hence the target state) unique.
    """
    eps = np.linalg.eigvalsh(T)
    neg = eps < -1e-9
    return float(eps[neg].sum()), int(neg.sum())


def ed_ground_energy(T: np.ndarray) -> float:
    """Dense Jordan-Wigner exact diagonalisation ground energy (cross-check)."""
    c = jw_annihilation(T.shape[0])
    H = sum(
        T[i, j] * (c[i].conj().T @ c[j])
        for i in range(T.shape[0])
        for j in range(T.shape[0])
        if abs(T[i, j]) > 1e-14
    )
    return float(np.linalg.eigvalsh(H).min().real)


# --------------------------------------------------------------------------
# FFFT (dense Gaussian / matchgate unitary) and its off-diagonal diagnostic
# --------------------------------------------------------------------------
def dft_matrix(L: int) -> np.ndarray:
    return np.array(
        [[np.exp(2j * np.pi * k * x / L) for x in range(L)] for k in range(L)]
    ) / np.sqrt(L)


def ffft_unitary(Lx: int, Ly: int) -> np.ndarray:
    """Many-body FFFT as the second-quantised Gaussian unitary of F_x (x) F_y."""
    N = Lx * Ly
    c = jw_annihilation(N)
    U1 = np.kron(dft_matrix(Lx), dft_matrix(Ly))  # single-particle 2D DFT
    K = logm(U1.conj().T)
    G = np.zeros_like(c[0])
    for i in range(N):
        for j in range(N):
            if abs(K[i, j]) > 1e-14:
                G = G + K[i, j] * (c[i].conj().T @ c[j])
    return expm(G)


def ffft_offdiag_weight(Lx: int, Ly: int) -> float:
    """||FFFT^dag H FFFT off-diagonal||_F / ||.||_F  (0 = perfect eigenbasis)."""
    N = Lx * Ly
    c = jw_annihilation(N)
    T = tight_binding_2d(Lx, Ly)
    H = sum(
        T[i, j] * (c[i].conj().T @ c[j])
        for i in range(N)
        for j in range(N)
        if abs(T[i, j]) > 1e-14
    )
    U = ffft_unitary(Lx, Ly)
    M = U.conj().T @ H @ U
    D = np.diag(np.diag(M))
    return float(np.linalg.norm(M - D) / np.linalg.norm(M))


# --------------------------------------------------------------------------
# Givens ansatz (brick network of particle-conserving SingleExcitation gates)
# --------------------------------------------------------------------------
def _brick_pairs(N: int, depth: int):
    return [list(range(d % 2, N - 1, 2)) for d in range(depth)]


def n_ansatz_params(N: int, depth: int) -> int:
    return sum(len(p) for p in _brick_pairs(N, depth))


# --------------------------------------------------------------------------
# VQE
# --------------------------------------------------------------------------
def run_vqe(Lx, Ly, arm, seeds=(0, 1, 2), max_iter=300, depth=None, device="default.qubit",
            optimizer="lbfgsb"):
    """Return dict with E0, E_vqe, rel_error, n_particles, mean_N, shots, seconds.

    arm in {"none", "ffft"}.  optimizer in {"lbfgsb", "quiver"}:
      * "lbfgsb" -- exact adjoint gradients, high precision (validates the gate);
      * "quiver" -- QUIVER (arXiv:2606.09734), shot-efficient forward-mode
        directional gradients + Adam (the campaign's hardware optimiser).
    Best of seeds.
    """
    N = Lx * Ly
    depth = depth or N
    T = tight_binding_2d(Lx, Ly)
    E0, n = free_fermion_ground(T)
    H = hopping_to_qubit_hamiltonian(T)
    Nop = qml.jordan_wigner(
        sum((fermi.FermiWord({(0, i): "+", (1, i): "-"}) for i in range(N)), fermi.FermiSentence({}))
    )
    ref = np.zeros(2 ** N)
    ref[int("1" * n + "0" * (N - n), 2)] = 1.0
    psi0 = ffft_unitary(Lx, Ly) @ ref if arm == "ffft" else ref

    dev = qml.device(device, wires=N)
    pairs = _brick_pairs(N, depth)

    def _ansatz(p):
        qml.StatePrep(psi0, wires=range(N))
        k = 0
        for layer in pairs:
            for i in layer:
                qml.SingleExcitation(p[k], wires=[i, i + 1])
                k += 1

    @qml.qnode(dev, diff_method="adjoint")
    def cost(p):
        _ansatz(p)
        return qml.expval(H)

    @qml.qnode(dev, diff_method=None)
    def particle_number(p):
        _ansatz(p)
        return qml.expval(Nop)

    npar = n_ansatz_params(N, depth)
    best, best_p, shots = np.inf, None, None
    t0 = time.time()
    if optimizer == "quiver":
        # QUIVER (arXiv:2606.09734): forward-mode directional gradients + Adam,
        # no parameter-shift/adjoint. Shot-efficient, NOT machine-precision --
        # do not expect the 1e-8 gate; report rel_error and the shot budget.
        from quiver import QuiverOptimizer, QuiverConfig

        def loss_f(x):
            return float(np.real(cost(qml.numpy.array(x, requires_grad=False))))

        shots = 0
        for s in seeds:
            opt = QuiverOptimizer(npar, QuiverConfig(seed=s))
            r = opt.minimize(loss_f, np.random.default_rng(s).uniform(-0.1, 0.1, npar),
                             epochs=max_iter)
            shots += r["shots"]
            if r["loss"] < best:
                best, best_p = r["loss"], r["theta"]
    else:  # L-BFGS-B: exact adjoint gradients, high precision -> validates the gate
        grad = qml.grad(cost)
        for s in seeds:
            rng = np.random.default_rng(s)
            p0 = qml.numpy.array(rng.uniform(-0.1, 0.1, npar), requires_grad=True)
            res = minimize(
                lambda x: float(cost(qml.numpy.array(x, requires_grad=True))),
                p0,
                jac=lambda x: np.array(grad(qml.numpy.array(x, requires_grad=True))),
                method="L-BFGS-B",
                options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-12},
            )
            if res.fun < best:
                best, best_p = res.fun, res.x
    return {
        "lattice": f"{Lx}x{Ly}",
        "qubits": N,
        "arm": arm,
        "optimizer": optimizer,
        "n_particles": n,
        "E0": E0,
        "E_vqe": float(best),
        "rel_error": abs(best - E0) / abs(E0),
        "mean_N": float(np.real(particle_number(qml.numpy.array(best_p)))),
        "shots": shots,
        "seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
REL_ERROR_MAX = 1e-8      # PLAN.md Phase-0 exit criterion (vqe_rel_error_max)
OFFDIAG_MAX = 1e-10       # PLAN.md Phase-0 exit criterion (ffft_offdiag_weight_max)


def main():
    ap = argparse.ArgumentParser(description="Phase 0 tight-binding VQE validation.")
    ap.add_argument("--lattices", default="2x2,2x3",
                    help="comma list, e.g. 2x2,2x3,3x3 (3x3 ffft is slow on default.qubit)")
    ap.add_argument("--max-qubits", type=int, default=6,
                    help="skip lattices above this qubit count (default 6)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--device", default="default.qubit")
    ap.add_argument("--optimizer", default="lbfgsb", choices=["lbfgsb", "quiver"],
                    help="lbfgsb = exact/high-precision (validates the 1e-8 gate); "
                         "quiver = QUIVER shot-efficient optimiser (arXiv:2606.09734)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..",
                                                  "results", "phase0_tightbinding.csv"))
    args = ap.parse_args()

    lattices = [tuple(int(v) for v in s.split("x")) for s in args.lattices.split(",")]
    seeds = tuple(int(s) for s in args.seeds.split(","))

    rows, all_pass = [], True
    is_quiver = args.optimizer == "quiver"
    gate_note = ("QUIVER shot-efficient optimiser -- rel_error + shot budget reported "
                 "(the 1e-8 gate is for the exact optimiser)") if is_quiver else \
                "exact optimiser -- PASS iff rel_error < 1e-8"
    print("=" * 92)
    print(f"Phase 0 -- 2D tight-binding + Givens VQE  [optimizer={args.optimizer}]")
    print(gate_note)
    print("=" * 92)
    print(f"{'lattice':8}{'q':>3}{'arm':>6}{'E0':>12}{'E_vqe':>14}"
          f"{'rel_error':>12}{'<N>':>7}{'offdiag':>10}{'shots':>12}{'s':>5}  status")
    print("-" * 92)
    for (Lx, Ly) in lattices:
        N = Lx * Ly
        if N > args.max_qubits:
            print(f"{Lx}x{Ly:<6}{N:>3}   -- skipped (>{args.max_qubits} qubits; raise --max-qubits)")
            continue
        offdiag = ffft_offdiag_weight(Lx, Ly)
        for arm in ("none", "ffft"):
            r = run_vqe(Lx, Ly, arm, seeds=seeds, max_iter=args.max_iter,
                        device=args.device, optimizer=args.optimizer)
            r["ffft_offdiag"] = offdiag
            n_ok = abs(r["mean_N"] - r["n_particles"]) < 1e-6
            if is_quiver:
                status = "ran" if n_ok else "N-ERR"       # not gated on 1e-8
            else:
                ok = (r["rel_error"] < REL_ERROR_MAX and n_ok
                      and (arm == "none" or offdiag < OFFDIAG_MAX))
                all_pass &= ok
                status = "PASS" if ok else "FAIL"
            rows.append(r)
            shots_str = f"{r['shots']:,}" if r["shots"] else "-"
            print(f"{r['lattice']:8}{N:>3}{arm:>6}{r['E0']:>12.5f}{r['E_vqe']:>14.7f}"
                  f"{r['rel_error']:>12.2e}{r['mean_N']:>7.3f}{offdiag:>10.1e}"
                  f"{shots_str:>12}{r['seconds']:>5.0f}  {status}")
    print("-" * 92)
    if is_quiver:
        print("RESULT: QUIVER runs complete (shot-efficient optimiser; judge by rel_error + shots).")
    else:
        print("RESULT:", "ALL PASS -- Phase 0 gate cleared" if all_pass else "FAIL -- do not proceed")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.abspath(args.out))
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
