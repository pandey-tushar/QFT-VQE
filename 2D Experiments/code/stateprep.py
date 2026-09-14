"""
FFFT as state preparation, not basis rotation. Spec: 2D Experiments/STATEPREP_SPEC.md

Real-space HVA on 2D Fermi-Hubbard (2x3, pbc_multi, 12 qubits, half filling). The ansatz
never changes, only the reference state does:
    product : |clustered> (sites 0..2 doubly occupied), the deliberately bad baseline
    hf      : FFFT|clustered> = Fermi sea, FFFT discarded after state prep. This is exactly
              Phase 1's matched 'none' arm, so it doubles as a reproduction check.
    random  : Haar-random state in the (N_up, N_dn) = (3, 3) sector, one per seed
hf_givens is checked, not swept: the Fermi sea written directly as a Slater determinant
(what a Givens network prepares) must equal FFFT|clustered> up to global phase. In a
state-vector simulator both circuits produce the same vector, so sweeping both would only
duplicate rows.

Engine code is ported from code/phase1.ipynb (cells 6 and 10), unchanged in substance.
Optimizer settings and init params match Phase 1 so numbers are directly comparable.

Usage (from repo root):
    python "2D Experiments/code/stateprep.py" --check     # sanity gate + timing, no sweep
    python "2D Experiments/code/stateprep.py"             # gate, sweep (resumable), analysis
    python "2D Experiments/code/stateprep.py" --analyze   # analysis only
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.linalg import expm, logm
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
RESULTS_CSV = RESULTS / "stateprep_hubbard.csv"
SUMMARY_CSV = RESULTS / "stateprep_summary.csv"
FIG = RESULTS / "figures" / "stateprep_rel_error.png"
PHASE1_CSV = RESULTS / "phase1_hubbard.csv"

CONVENTION = "pbc_multi"
LX, LY = 2, 3
US = [0.0, 1.0, 2.0, 4.0, 8.0]
DEPTHS = [2, 4, 6]
SEEDS = list(range(5))
ARMS = ["product", "hf", "random", "neel"]
MAXITER = 200

RUN_FIELDS = ["run_key", "lattice", "n_qubits", "convention", "U", "arm", "depth", "seed",
              "optimizer", "E0", "E_ref", "E_vqe", "rel_error", "rel_init", "improvement",
              "corr_frac", "mean_N", "n_params", "nfev", "wall_s", "numpy", "scipy"]


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


# ---- lattice + engine (ported from phase1.ipynb) ---------------------------------

def tight_binding_2d(Lx, Ly, t=1.0, convention=CONVENTION):
    N = Lx * Ly; idx = lambda x, y: x * Ly + y; T = np.zeros((N, N), complex); edges = []
    for x in range(Lx):
        for y in range(Ly):
            i = idx(x, y)
            for dx, dy in ((1, 0), (0, 1)):
                j = idx((x + dx) % Lx, (y + dy) % Ly)
                if i == j: continue
                if convention == "pbc_multi": T[i, j] += -t; T[j, i] += -t
                else: edges.append(frozenset((i, j)))
    for e in set(edges):
        a, b = tuple(e); T[a, b] += -t; T[b, a] += -t
    return T


def dft(L):
    return np.array([[np.exp(2j * np.pi * k * x / L) for x in range(L)] for k in range(L)]) / np.sqrt(L)


def _jw_sparse(N):
    I = sp.identity(2, format="csr", dtype=complex)
    Z = sp.csr_matrix(np.diag([1., -1.]).astype(complex))
    sm = sp.csr_matrix(np.array([[0., 1.], [0., 0.]], complex)); ops = []
    for i in range(N):
        M = None
        for k in range(N):
            b = Z if k < i else (sm if k == i else I)
            M = b if M is None else sp.kron(M, b, format="csr")
        ops.append(M)
    return ops


def ffft_single_particle(Lx, Ly):
    ns = Lx * Ly; N = 2 * ns
    U1 = np.kron(dft(Lx), dft(Ly)); Usp = np.zeros((N, N), complex)
    for s in (0, 1):
        for i in range(ns):
            for j in range(ns): Usp[2 * i + s, 2 * j + s] = U1[i, j]
    return Usp


def build_engine(Lx, Ly, t=1.0):
    ns = Lx * Ly; N = 2 * ns; dim = 2 ** N; n_elec = ns
    t0 = time.time()
    T = tight_binding_2d(Lx, Ly, t)
    c = _jw_sparse(N); cd = [x.getH().tocsr() for x in c]; num = [cd[m] @ c[m] for m in range(N)]
    Hhop = sp.csr_matrix((dim, dim), dtype=complex)
    for s in (0, 1):
        for i in range(ns):
            for j in range(ns):
                if abs(T[i, j]) > 1e-14: Hhop = Hhop + T[i, j] * (cd[2 * i + s] @ c[2 * j + s])
    Iden = sp.identity(dim, format="csr", dtype=complex); Hint = sp.csr_matrix((dim, dim), dtype=complex)
    for i in range(ns): Hint = Hint + ((num[2 * i] - 0.5 * Iden) @ (num[2 * i + 1] - 0.5 * Iden))
    Usp = ffft_single_particle(Lx, Ly)
    Kk = logm(Usp.conj().T)  # valid log, not anti-Hermitian (branch cut); see phase1.ipynb
    G = sp.csr_matrix((dim, dim), dtype=complex)
    for a in range(N):
        for b in range(N):
            if abs(Kk[a, b]) > 1e-14: G = G + Kk[a, b] * (cd[a] @ c[b])
    di = np.real(Hint.diagonal())
    ref = np.zeros(dim, complex); ref[int("1" * n_elec + "0" * (N - n_elec), 2)] = 1.0
    # Only the Fermi sea FFFT|ref> is needed downstream, so keep the vector and drop the
    # dense 4096x4096 FFFT right away (RAM is tight on a laptop).
    FFFT = expm(G.toarray()); del G, c, cd, num, Hint
    ffft_unit = float(np.linalg.norm(FFFT.conj().T @ FFFT - np.eye(dim)))
    FS = FFFT @ ref; del FFFT
    Hh = Hhop.toarray(); del Hhop
    wh, Vh = np.linalg.eigh(Hh); Vhd = Vh.conj().T.copy()   # computed once, not per energy call
    bits = np.arange(dim)
    up_mask = sum(1 << (N - 1 - m) for m in range(0, N, 2))    # mode m sits at bit N-1-m
    n_up = np.array([bin(b & up_mask).count("1") for b in bits])
    Ndiag = np.array([bin(b).count("1") for b in bits])
    print(f"[{ts()}] built {Lx}x{Ly} [{CONVENTION}] engine in {time.time() - t0:.0f}s (dim={dim})")
    return dict(Hhop=Hh, di=di, wh=wh, Vh=Vh, Vhd=Vhd, FS=FS, ffft_unit=ffft_unit, ref=ref, T=T,
                Lx=Lx, Ly=Ly, ns=ns, N=N,
                dim=dim, n_elec=n_elec, Ndiag=Ndiag, n_up=n_up)


def energy_and_grad(ENG, psi0, U, p, Ld):
    """HVA prod_l exp(-i phi_l H_int) exp(-i theta_l H_hop)|psi0>, adjoint gradient (phase1 cell 10)."""
    Vh, Vhd, wh, di, Hh = ENG["Vh"], ENG["Vhd"], ENG["wh"], ENG["di"], ENG["Hhop"]
    psi = psi0.copy(); states = [psi.copy()]
    for l in range(Ld):
        psi = Vh @ (np.exp(-1j * p[2 * l] * wh) * (Vhd @ psi)); states.append(psi.copy())
        psi = np.exp(-1j * p[2 * l + 1] * di) * psi; states.append(psi.copy())
    Hpsi = Hh @ psi + U * (di * psi); E = float(np.real(np.vdot(psi, Hpsi))); chi = Hpsi
    g = np.zeros(2 * Ld)
    for gi in range(2 * Ld - 1, -1, -1):
        pk = p[gi]; psik = states[gi + 1]
        if gi % 2 == 0:
            g[gi] = 2 * np.imag(np.vdot(chi, Hh @ psik)); chi = Vh @ (np.exp(1j * pk * wh) * (Vhd @ chi))
        else:
            g[gi] = 2 * np.imag(np.vdot(chi, di * psik)); chi = np.exp(1j * pk * di) * chi
    return E, g


def final_state(ENG, psi0, p, Ld):
    Vh, Vhd, wh, di = ENG["Vh"], ENG["Vhd"], ENG["wh"], ENG["di"]
    psi = psi0.copy()
    for l in range(Ld):
        psi = Vh @ (np.exp(-1j * p[2 * l] * wh) * (Vhd @ psi))
        psi = np.exp(-1j * p[2 * l + 1] * di) * psi
    return psi


def ground_energy(ENG, U):
    from scipy.sparse.linalg import LinearOperator, eigsh
    Hh, di, dim = ENG["Hhop"], ENG["di"], ENG["dim"]
    op = LinearOperator((dim, dim), matvec=lambda v: Hh @ v + U * (di * v), dtype=complex)
    return float(eigsh(op, k=1, which="SA", return_eigenvectors=False, tol=0)[0])


def mean_N(ENG, psi):
    return float(np.real(np.sum(np.abs(psi) ** 2 * ENG["Ndiag"])))


# ---- reference states ------------------------------------------------------------

def slater_fermi_sea(ENG):
    """Fermi sea as an explicit Slater determinant (what a Givens network prepares).
    Amplitude of |a1<...<aK> = c+_a1...c+_aK|0> is det(Phi[S, :]) with Phi the occupied orbitals."""
    T, ns, N, dim = ENG["T"], ENG["ns"], ENG["N"], ENG["dim"]
    w, V = np.linalg.eigh(T); nf = ns // 2
    Phi = np.zeros((N, 2 * nf), complex)
    for s in (0, 1):
        for j in range(nf):
            Phi[s::2, s * nf + j] = V[:, j]            # spin s orbital j on modes 2i+s
    psi = np.zeros(dim, complex)
    for b in np.where(ENG["Ndiag"] == 2 * nf)[0]:
        occ = [m for m in range(N) if (b >> (N - 1 - m)) & 1]
        psi[b] = np.linalg.det(Phi[occ, :])
    return psi / np.linalg.norm(psi), float(w[nf] - w[nf - 1])


def reference(ENG, arm, seed):
    if arm == "product":
        return ENG["ref"].copy()
    if arm == "hf":
        return ENG["FS"].copy()
    if arm == "neel":
        # checkerboard product state, one electron per site, spin (x+y)%2. The U -> infinity
        # style reference; Ly=3 is odd so the periodic lattice is not bipartite (frustrated).
        N, Ly = ENG["N"], ENG["Ly"]; b = 0
        for i in range(ENG["ns"]):
            x, y = divmod(i, Ly)
            b |= 1 << (N - 1 - (2 * i + (x + y) % 2))
        psi = np.zeros(ENG["dim"], complex); psi[b] = 1.0
        return psi
    if arm == "random":
        rng = np.random.default_rng(10_000 + seed)
        nf = ENG["ns"] // 2
        mask = (ENG["n_up"] == nf) & ((ENG["Ndiag"] - ENG["n_up"]) == nf)
        psi = np.zeros(ENG["dim"], complex)
        psi[mask] = rng.normal(size=mask.sum()) + 1j * rng.normal(size=mask.sum())
        return psi / np.linalg.norm(psi)
    raise ValueError(arm)


# ---- sanity gate -----------------------------------------------------------------

def sanity_gate(ENG):
    FS = ENG["FS"]
    unit = ENG["ffft_unit"]
    print(f"[1] ||F^dag F - I||              = {unit:.2e}  (expect < 1e-8)")
    assert unit < 1e-8

    sd, gap = slater_fermi_sea(ENG)
    ov = abs(np.vdot(sd, FS))
    print(f"[2] single-particle gap          = {gap:.4f}  (expect > 0, else Fermi sea not unique)")
    print(f"    |<Slater(Givens) | FFFT ref>|  = {ov:.12f}  (expect 1: hf_givens == hf)")
    assert gap > 1e-9 and abs(ov - 1) < 1e-8, "hf and hf_givens differ -> reference construction is wrong"

    E0_0 = ground_energy(ENG, 0.0)
    e_hf, _ = energy_and_grad(ENG, FS, 0.0, np.zeros(4), 2)
    print(f"[3] U=0 theta=0 hf rel error     = {abs(e_hf - E0_0) / abs(E0_0):.2e}  (expect < 1e-8)")
    assert abs(e_hf - E0_0) / abs(E0_0) < 1e-8

    for arm in ARMS:
        psi = reference(ENG, arm, 0)
        n = mean_N(ENG, psi); nup = float(np.sum(np.abs(psi) ** 2 * ENG["n_up"]))
        print(f"[4] {arm:8s} <N> = {n:.6f}  <N_up> = {nup:.6f}  (expect {ENG['n_elec']}, {ENG['n_elec'] // 2})")
        assert abs(n - ENG["n_elec"]) < 1e-9 and abs(nup - ENG["n_elec"] // 2) < 1e-9

    pg = np.random.default_rng(0).uniform(-0.4, 0.4, 4); psi0 = reference(ENG, "random", 1)
    _, ga = energy_and_grad(ENG, psi0, 2.0, pg, 2); gn = np.zeros(4); h = 1e-5
    for k in range(4):
        pp = pg.copy(); pp[k] += h; pm = pg.copy(); pm[k] -= h
        gn[k] = (energy_and_grad(ENG, psi0, 2.0, pp, 2)[0] - energy_and_grad(ENG, psi0, 2.0, pm, 2)[0]) / (2 * h)
    print(f"[5] max|analytic - finite grad|  = {np.max(np.abs(ga - gn)):.2e}  (expect < 1e-6)")
    assert np.max(np.abs(ga - gn)) < 1e-6

    t0 = time.time()
    for _ in range(3): energy_and_grad(ENG, FS, 4.0, np.zeros(12), 6)
    print(f"[6] one energy+grad at L=6       = {(time.time() - t0) / 3 * 1000:.0f} ms")
    print("SANITY GATE PASSED.\n")


# ---- sweep -----------------------------------------------------------------------

def sweep(ENG):
    lat = f"{LX}x{LY}"
    done = set()
    if RESULTS_CSV.exists() and RESULTS_CSV.stat().st_size > 0:
        done = set(pd.read_csv(RESULTS_CSV)["run_key"].astype(str))
        print(f"resuming: {len(done)} runs already in {RESULTS_CSV.name}")
    else:
        with open(RESULTS_CSV, "w", newline="") as f:
            csv.DictWriter(f, RUN_FIELDS).writeheader()

    total = len(US) * len(ARMS) * len(DEPTHS) * len(SEEDS)
    t_start = time.time(); n_new = 0
    for U in US:
        E0 = ground_energy(ENG, U)
        for arm in ARMS:
            for L in DEPTHS:
                rel_init = rel = float("nan")   # stays nan if every seed was already done
                for s in SEEDS:
                    key = f"{lat}|{CONVENTION}|U{U:g}|{arm}|L{L}|L-BFGS-B|s{s}"
                    if key in done: continue
                    psi0 = reference(ENG, arm, s)
                    E_ref = energy_and_grad(ENG, psi0, U, np.zeros(2 * L), L)[0]
                    rel_init = abs(E_ref - E0) / abs(E0); denom = E_ref - E0
                    p0 = np.random.default_rng(s).uniform(-0.5, 0.5, 2 * L)   # same as Phase 1
                    t0 = time.time()
                    r = minimize(lambda p: energy_and_grad(ENG, psi0, U, p, L), p0, jac=True,
                                 method="L-BFGS-B", options={"maxiter": MAXITER, "ftol": 1e-13, "gtol": 1e-10})
                    fb = float(r.fun)
                    assert fb >= E0 - 1e-9, f"E_vqe below E0 at {key}"
                    rel = abs(fb - E0) / abs(E0)
                    row = dict(run_key=key, lattice=lat, n_qubits=ENG["N"], convention=CONVENTION, U=U,
                               arm=arm, depth=L, seed=s, optimizer="L-BFGS-B", E0=E0, E_ref=E_ref,
                               E_vqe=fb, rel_error=rel, rel_init=rel_init, improvement=rel_init - rel,
                               corr_frac=(E_ref - fb) / denom if abs(denom) > 1e-12 else np.nan,
                               mean_N=mean_N(ENG, final_state(ENG, psi0, r.x, L)), n_params=2 * L,
                               nfev=int(r.nfev), wall_s=time.time() - t0,
                               numpy=np.__version__, scipy=scipy.__version__)
                    with open(RESULTS_CSV, "a", newline="") as f:
                        csv.DictWriter(f, RUN_FIELDS).writerow(row)
                    done.add(key); n_new += 1
                print(f"[{ts()}] U={U:g} {arm:8s} L={L}  rel_init={rel_init:.2e}  last rel={rel:.2e}  "
                      f"[{len(done)}/{total}, {(time.time() - t_start) / 60:.1f} min]", flush=True)


# ---- analysis --------------------------------------------------------------------

def cliffs_delta(x, y):
    """P(x > y) - P(x < y). Negative = x has lower error than y."""
    x = np.asarray(x)[:, None]; y = np.asarray(y)[None, :]
    return float(np.mean(np.sign(x - y)))


def analyze():
    df = pd.read_csv(RESULTS_CSV)
    print(f"\n{len(df)} runs in {RESULTS_CSV.name}")

    print("\nmedian rel_error (rows U, columns arm)")
    for L, g in df.groupby("depth"):
        print(f"\n  HVA L={L}")
        print(g.pivot_table(index="U", columns="arm", values="rel_error", aggfunc="median")
              .reindex(columns=ARMS).to_string(float_format=lambda v: f"{v:.2e}"))

    print("\nmedian rel_init, the reference itself before optimizing (rows U, columns arm)")
    print(df.pivot_table(index="U", columns="arm", values="rel_init", aggfunc="median")
          .reindex(columns=ARMS).to_string(float_format=lambda v: f"{v:.2e}"))

    rows = []
    for (U, L), g in df.groupby(["U", "depth"]):
        e = {a: g[g["arm"] == a]["rel_error"].values for a in ARMS}
        rows.append(dict(U=U, depth=L,
                         **{f"med_{a}": float(np.median(e[a])) if len(e[a]) else np.nan for a in ARMS},
                         **{f"cliffs_hf_vs_{a}": cliffs_delta(e["hf"], e[a]) if len(e["hf"]) and len(e[a]) else np.nan
                            for a in ARMS if a != "hf"}))
    summ = pd.DataFrame(rows)
    summ.to_csv(SUMMARY_CSV, index=False)
    print("\nCliff's delta per (U, L), negative = hf has lower error")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"saved {SUMMARY_CSV.name}")

    if PHASE1_CSV.exists():
        p1 = pd.read_csv(PHASE1_CSV)
        p1 = p1[(p1["arm"] == "none") & (p1["optimizer"] == "L-BFGS-B")]
        m = df[df["arm"] == "hf"].merge(p1, on=["U", "depth", "seed"], suffixes=("", "_p1"))
        if len(m):
            d = np.abs(m["rel_error"] - m["rel_error_p1"])
            print(f"\nreproduction: hf vs Phase 1 'none', {len(m)} matched runs, "
                  f"max |rel_error diff| = {d.max():.2e}, median = {d.median():.2e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(15, 4.5), sharey=True)
    colors = {"product": "#D55E00", "hf": "#0072B2", "random": "#999999", "neel": "#CC79A7"}
    for ax, L in zip(axes, DEPTHS):
        g = df[df["depth"] == L]
        for arm in ARMS:
            a = g[g["arm"] == arm].groupby("U")
            med = a["rel_error"].median(); ini = a["rel_init"].median()
            ax.plot(med.index, med.values, "o-", color=colors[arm], label=f"{arm} final")
            ax.plot(ini.index, ini.values, "x:", color=colors[arm], alpha=0.6, label=f"{arm} start")
        ax.set_yscale("log"); ax.set_title(f"HVA L={L}"); ax.set_xlabel("U/t"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("relative error (median over 5 seeds)")
    axes[-1].legend(fontsize=7)
    fig.suptitle("2D Hubbard 2x3 (anisotropic, pbc_multi): same real-space HVA, different reference")
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print(f"saved {FIG.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="sanity gate + timing only")
    ap.add_argument("--analyze", action="store_true", help="analysis only")
    args = ap.parse_args()
    if args.analyze:
        analyze(); return
    print(f"[{ts()}] building engine")
    ENG = build_engine(LX, LY)
    sanity_gate(ENG)
    if args.check:
        return
    sweep(ENG)
    analyze()


if __name__ == "__main__":
    main()
