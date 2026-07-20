"""
hubbard_fair_baseline.py
========================

Is the 2x2-Hubbard "FFFT advantage" real, or an under-converged baseline?

The exploratory sweep (hubbard_sweep_2d.py) used a SHALLOW HVA (L=2) and found the
no-transform ``none`` arm at ~45% relative error even at U=0 -- where the model is
FREE fermions and the ground state is a single Slater determinant that a
well-converged ansatz should reach easily. That makes the "advantage" suspect: it
may just measure that a 2-layer ansatz cannot converge from a fixed reference,
not that FFFT is genuinely 0.45 better.

This script gives the baseline a FAIR chance: it sweeps the HVA depth
L in {2,4,6,8} and uses several seeds (best AND median reported), for BOTH arms
at matched settings, and asks:

  (a) does the ``none`` arm fall toward 0 at U=0 as depth increases?
      -> if yes, the L=2 baseline was under-converged.
  (b) at matched (deep) L, does FFFT still beat ``none`` across U, and does the
      gap shrink with U?  -> that is the RQ1/RQ4 signal, on a fair baseline.

Optimiser: L-BFGS-B (exact statevector, high precision). We deliberately remove
optimiser shot-noise so the question is purely ansatz expressivity / convergence.

HONEST CAVEATS
--------------
* Still 2x2 periodic: Fermi-level degeneracy (zero modes) and doubled wrap-around
  bonds. A clean RQ1 result needs a non-degenerate lattice (2x3+).
* HVA's reachable set is limited by the {H_hop, H_int} algebra, so "fair" is not
  "exact"; report how low each arm actually gets.
* best-of-seeds is a selection effect -> we also report the median and spread.

Engine: exact statevector (NumPy); H_hop diagonalised once so each layer is a
fast phase multiply. Runtime: ~1-2 min.

Requires: numpy, scipy (matplotlib optional for the plot).
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import minimize


# ---- fermions / lattice ---------------------------------------------------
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
    """H_hop, H_int (dense, spinful, PH-symmetric), FFFT unitary, reference index."""
    ns = Lx * Ly; N = 2 * ns; c = jw_annihilation(N)
    n = [c[m].conj().T @ c[m] for m in range(N)]; T = tb_hopping(Lx, Ly, t)
    dim = 2 ** N
    H_hop = np.zeros((dim, dim), complex)
    for s in (0, 1):
        for i in range(ns):
            for j in range(ns):
                if abs(T[i, j]) > 1e-14:
                    H_hop += T[i, j] * (c[2 * i + s].conj().T @ c[2 * j + s])
    half = np.eye(dim); H_int = np.zeros((dim, dim), complex)
    for i in range(ns):
        H_int += (n[2 * i] - 0.5 * half) @ (n[2 * i + 1] - 0.5 * half)
    U1 = np.kron(dft(Lx), dft(Ly)); U8 = np.zeros((N, N), complex)
    for s in (0, 1):
        for i in range(ns):
            for j in range(ns):
                U8[2 * i + s, 2 * j + s] = U1[i, j]
    K = logm(U8.conj().T); G = np.zeros((dim, dim), complex)
    for a in range(N):
        for b in range(N):
            if abs(K[a, b]) > 1e-14:
                G += K[a, b] * (c[a].conj().T @ c[b])
    FFFT = expm(G)
    ref_idx = int("1" * 4 + "0" * (N - 4), 2)          # |1111 0000>, half filling
    return H_hop, H_int, FFFT, ref_idx


# ---- HVA VQE with variable depth L ---------------------------------------
def vqe(H_hop, H_int, FFFT, ref_idx, U, arm, L, seeds, max_iter=300):
    """Return dict: E0, best rel_error, median rel_error, spread, over seeds."""
    dim = H_hop.shape[0]
    Hf = H_hop + U * H_int
    E0 = float(np.linalg.eigvalsh(Hf).min().real)
    wh, Vh = np.linalg.eigh(H_hop)               # diagonalise the hopping once
    d_int = np.real(np.diag(H_int))              # interaction is diagonal
    ref = np.zeros(dim, complex); ref[ref_idx] = 1.0
    psi0 = FFFT @ ref if arm == "ffft" else ref

    def energy(p):
        psi = psi0.copy()
        for l in range(L):
            psi = Vh @ (np.exp(-1j * p[2 * l] * wh) * (Vh.conj().T @ psi))   # exp(-i th H_hop)
            psi = np.exp(-1j * p[2 * l + 1] * d_int) * psi                   # exp(-i ph H_int)
        return float(np.real(psi.conj() @ (Hf @ psi)))

    rels = []
    for s in seeds:
        p0 = np.random.default_rng(s).uniform(-0.5, 0.5, 2 * L)
        res = minimize(energy, p0, method="L-BFGS-B",
                       options={"maxiter": max_iter, "maxfun": 4000, "ftol": 1e-13})
        rels.append(abs(res.fun - E0) / abs(E0) if abs(E0) > 1e-12 else abs(res.fun - E0))
    rels = np.array(rels)
    return {"E0": E0, "rel_best": float(rels.min()), "rel_median": float(np.median(rels)),
            "rel_spread": float(rels.max() - rels.min())}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Fair-baseline 2x2 Hubbard depth/seed sweep.")
    ap.add_argument("--depths", default="2,4,6,8", help="HVA layer counts to sweep")
    ap.add_argument("--Us", default="0,1,2,4", help="U/t values")
    ap.add_argument("--seeds", type=int, default=8, help="number of seeds (0..seeds-1)")
    ap.add_argument("--plot", action="store_true", help="also save a plot")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..",
                                                  "results", "hubbard_fair_baseline.csv"))
    args = ap.parse_args()
    depths = [int(x) for x in args.depths.split(",")]
    Us = [float(x) for x in args.Us.split(",")]
    seeds = tuple(range(args.seeds))

    H_hop, H_int, FFFT, ref_idx = build(2, 2)
    fields = ["U_over_t", "L", "none_best", "none_median", "ffft_best", "ffft_median", "advantage_best"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    csv_f = open(args.out, "w", newline=""); csv_w = csv.DictWriter(csv_f, fieldnames=fields)
    csv_w.writeheader(); csv_f.flush()
    rows = []
    print("=" * 96, flush=True)
    print(f"2x2 Hubbard -- fair-baseline test (L-BFGS-B, {len(seeds)} seeds; best / median rel_error)")
    print("=" * 96)
    header = f"{'U/t':>4}{'L':>4}" + "".join(f"{a:>26}" for a in
             ("none best/median", "ffft best/median", "advantage(best)"))
    print(header); print("-" * 96, flush=True)
    for U in Us:
        for L in depths:
            rn = vqe(H_hop, H_int, FFFT, ref_idx, U, "none", L, seeds)
            rf = vqe(H_hop, H_int, FFFT, ref_idx, U, "ffft", L, seeds)
            adv = rn["rel_best"] - rf["rel_best"]
            print(f"{U:>4.0f}{L:>4}"
                  f"{rn['rel_best']:>13.2e}{rn['rel_median']:>13.2e}"
                  f"{rf['rel_best']:>13.2e}{rf['rel_median']:>13.2e}"
                  f"{adv:>+26.2e}", flush=True)
            row = {"U_over_t": U, "L": L,
                   "none_best": rn["rel_best"], "none_median": rn["rel_median"],
                   "ffft_best": rf["rel_best"], "ffft_median": rf["rel_median"],
                   "advantage_best": adv}
            rows.append(row); csv_w.writerow(row); csv_f.flush()   # incremental -> survives interruption
        print("-" * 96, flush=True)
    csv_f.close()

    # ---- verdicts (defined before the run) --------------------------------
    Lmax = max(depths)
    u0 = [r for r in rows if r["U_over_t"] == Us[0] and r["L"] == Lmax]
    deep = [r for r in rows if r["L"] == Lmax]
    print("\nVERDICT")
    if u0:
        nb = u0[0]["none_best"]
        conv = nb < 1e-2
        print(f"  (a) none arm at U={Us[0]:.0f}, L={Lmax}: rel_best={nb:.2e} -> "
              f"{'CONVERGED (L=2 baseline was under-converged)' if conv else 'STILL not converged'}")
    surv = [r for r in deep if r["advantage_best"] > 0]
    print(f"  (b) at L={Lmax}: FFFT beats none in {len(surv)}/{len(deep)} of the U values "
          f"(advantage_best>0).")
    advs = [r["advantage_best"] for r in sorted(deep, key=lambda r: r['U_over_t'])]
    print(f"      advantage(best) vs U at L={Lmax}: " +
          ", ".join(f"U={r['U_over_t']:.0f}:{r['advantage_best']:+.2e}"
                    for r in sorted(deep, key=lambda r: r['U_over_t'])))
    print("      -> If the advantage stays clearly >0 at a converged baseline, that supports RQ1;")
    print("         if it collapses to ~0 once none converges, the earlier 'advantage' was an artifact.")
    print("  CAVEATS: 2x2 is Fermi-level degenerate; HVA is not exact; single lattice -> provisional.")

    print("\nwrote", os.path.abspath(args.out))

    if args.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for U in Us:
            sub = sorted([r for r in rows if r["U_over_t"] == U], key=lambda r: r["L"])
            ax[0].plot([r["L"] for r in sub], [r["none_best"] for r in sub], "o-", label=f"none U={U:.0f}")
            ax[0].plot([r["L"] for r in sub], [r["ffft_best"] for r in sub], "s--", label=f"ffft U={U:.0f}")
        ax[0].set_yscale("log"); ax[0].set_xlabel("HVA depth L"); ax[0].set_ylabel("rel_error (best)")
        ax[0].set_title("Convergence vs depth"); ax[0].legend(fontsize=6, ncol=2)
        dd = sorted(deep, key=lambda r: r["U_over_t"])
        ax[1].plot([r["U_over_t"] for r in dd], [r["advantage_best"] for r in dd], "d-", color="crimson")
        ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xlabel("U/t")
        ax[1].set_ylabel(f"advantage at L={Lmax}"); ax[1].set_title("FFFT advantage vs U (fair baseline)")
        p = os.path.join(os.path.dirname(os.path.abspath(args.out)), "hubbard_fair_baseline.png")
        plt.tight_layout(); plt.savefig(p, dpi=120); print("wrote", p)


if __name__ == "__main__":
    main()
