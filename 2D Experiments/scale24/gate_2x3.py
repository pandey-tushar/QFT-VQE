"""
Reproduction gate for the sector engine on the paper's 2x3 lattice (12 qubits).

Pass/fail criteria are fixed here, before the run:
  G1  lift(exp(-i th T)) == exp(-i th h) per species                     max|diff| < 1e-10
  G2  dense FFFT|clustered> mapped to the sector == lift(F) |clustered> up to a global phase
      (|<.|.>| == 1, |1 - ov| < 1e-10) and |<Slater Fermi sea | FFFT|clustered>>| == 1
      [revised after the first run: the first version compared amplitudes directly and failed on
       an unobservable global phase; F itself is tested beyond a global phase by the sandwich in G3]
  G3  energy and gradient, dense vs sector, arms product/hf/neel/random and the FFFT sandwich,
      U = 2, L = 2 and 6, random parameters                               max|diff| < 1e-9
  G4  sector ground energy == dense ground energy (full space), U in 0,1,2,4,8   < 1e-9
  G5  rerun every stored 2x3 L-BFGS-B run (stateprep: 300 runs; phase1 none + FFFT-Sandwich: 150 runs)
      with the sector engine and the same init/optimizer settings; report per-run |delta rel_error|.
      Pass: every run within 1e-6 relative error OR the same median per (arm, U, depth) cell to 1e-6.
Only if G1-G4 pass and G5 passes does the 3x4 run go ahead.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import expm, logm
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code"))
import hubbard_sector as hs
import stateprep as dense

RES = HERE.parent / "results"
MAXITER = 200
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)


def dense_ffft(Ed):
    N = Ed["N"]; dim = Ed["dim"]
    c = dense._jw_sparse(N); cd = [x.getH().tocsr() for x in c]
    Kk = logm(dense.ffft_single_particle(Ed["Lx"], Ed["Ly"]).conj().T)
    G = sp.csr_matrix((dim, dim), dtype=complex)
    for a in range(N):
        for b in range(N):
            if abs(Kk[a, b]) > 1e-14: G = G + Kk[a, b] * (cd[a] @ c[b])
    return expm(G.toarray())


def dense_eg_happ(Ed, psi0, Happ, p, Ld):
    """phase1 energy_and_grad (matched-reference arms take a folded Happ)."""
    Vh, Vhd, wh, di, Hh = Ed["Vh"], Ed["Vhd"], Ed["wh"], Ed["di"], Ed["Hhop"]
    psi = psi0.copy(); states = [psi.copy()]
    for l in range(Ld):
        psi = Vh @ (np.exp(-1j * p[2 * l] * wh) * (Vhd @ psi)); states.append(psi.copy())
        psi = np.exp(-1j * p[2 * l + 1] * di) * psi; states.append(psi.copy())
    Hpsi = Happ(psi); E = float(np.real(np.vdot(psi, Hpsi))); chi = Hpsi; g = np.zeros(2 * Ld)
    for gi in range(2 * Ld - 1, -1, -1):
        pk = p[gi]; psik = states[gi + 1]
        if gi % 2 == 0:
            g[gi] = 2 * np.imag(np.vdot(chi, Hh @ psik)); chi = Vh @ (np.exp(1j * pk * wh) * (Vhd @ chi))
        else:
            g[gi] = 2 * np.imag(np.vdot(chi, di * psik)); chi = np.exp(1j * pk * di) * chi
    return E, g


def main():
    ok = True
    Ed = dense.build_engine(2, 3)
    Es = hs.build_engine(2, 3)
    F = hs.ffft_lift(Es)

    # G1
    th = 0.37
    d1 = np.max(np.abs(hs.lift(expm(-1j * th * Es["T"]), Es["conf"]) - expm(-1j * th * Es["h"])))
    print(f"G1 lift(exp(-i th T)) vs exp(-i th h)          {d1:.2e}"); ok &= d1 < 1e-10

    # G2
    Fd_dense = dense_ffft(Ed)
    FS_map = hs.to_sector(Es, Ed["FS"])
    FSl = hs.frame_apply(F, hs.reference(Es, "product"))
    ph = np.vdot(FS_map.ravel(), FSl.ravel())
    ov = abs(np.vdot(hs.fermi_sea(Es).ravel(), FS_map.ravel()))
    print(f"G2 <dense FFFT ref | lift FFFT ref> = {ph:.12f} (|.| = {abs(ph):.12f})   |<Slater|FFFT ref>| = {ov:.12f}")
    ok &= abs(1 - abs(ph)) < 1e-10 and abs(1 - ov) < 1e-10

    # G3
    rng = np.random.default_rng(7); worst = 0.0; U = 2.0
    for L in (2, 6):
        p = rng.uniform(-0.6, 0.6, 2 * L)
        for arm in ("product", "hf", "neel", "random"):
            psi_d = dense.reference(Ed, arm, 3)
            Ed_ = dense.energy_and_grad(Ed, psi_d, U, p, L)
            psi_s = hs.to_sector(Es, psi_d)
            Es_ = hs.energy_and_grad(Es, psi_s, lambda X: hs.ham_apply(Es, X, U), p, L)
            d = max(abs(Ed_[0] - Es_[0]), np.max(np.abs(Ed_[1] - Es_[1]))); worst = max(worst, d)
            print(f"G3 L={L} {arm:8s} E {Ed_[0]: .12f} vs {Es_[0]: .12f}  max|dE|,|dg| = {d:.2e}")
        # sandwich: dense phase1 definition vs sector
        Fm = Fd_dense; Fmd = Fm.conj().T
        Happ_d = lambda x: Fmd @ (Ed["Hhop"] @ (Fm @ x) + U * (Ed["di"] * (Fm @ x)))
        Ed_ = dense_eg_happ(Ed, Fmd @ Ed["FS"], Happ_d, p, L)
        psi0_s, Happ_s = hs.make_arm(Es, "sandwich", U, F=F)
        Es_ = hs.energy_and_grad(Es, psi0_s, Happ_s, p, L)
        d = max(abs(Ed_[0] - Es_[0]), np.max(np.abs(Ed_[1] - Es_[1]))); worst = max(worst, d)
        print(f"G3 L={L} sandwich E {Ed_[0]: .12f} vs {Es_[0]: .12f}  max|dE|,|dg| = {d:.2e}")
    ok &= worst < 1e-9

    # G4
    e0 = {}
    for U in (0.0, 1.0, 2.0, 4.0, 8.0):
        a, b = dense.ground_energy(Ed, U), hs.ground_energy(Es, U); e0[U] = b
        print(f"G4 U={U:g}  E0 dense(full space) {a:.12f}  sector {b:.12f}  diff {abs(a - b):.1e}")
        ok &= abs(a - b) < 1e-9
    print("G1-G4", "PASSED" if ok else "FAILED", flush=True)
    if not ok:
        sys.exit(1)

    # G5: rerun stored runs
    sp_df = pd.read_csv(RES / "stateprep_hubbard.csv")
    p1 = pd.read_csv(RES / "phase1_hubbard.csv")
    p1 = p1[(p1.lattice == "2x3") & (p1.optimizer == "L-BFGS-B") & p1.arm.isin(["none", "FFFT-Sandwich"])]
    rows = []; t0 = time.time()
    jobs = [("stateprep", r.arm, r.U, int(r.depth), int(r.seed), r.rel_error) for r in sp_df.itertuples()]
    jobs += [("phase1", "hf" if r.arm == "none" else "sandwich", r.U, int(r.depth), int(r.seed), r.rel_error)
             for r in p1.itertuples()]
    for src, arm, U, L, s, rel_old in jobs:
        if arm == "random":
            psi0 = hs.to_sector(Es, dense.reference(Ed, "random", s)); Happ = lambda X, U=U: hs.ham_apply(Es, X, U)
        else:
            psi0, Happ = hs.make_arm(Es, arm, U, s, F=F)
        p0 = np.random.default_rng(s).uniform(-0.5, 0.5, 2 * L)
        r = minimize(lambda p: hs.energy_and_grad(Es, psi0, Happ, p, L), p0, jac=True, method="L-BFGS-B",
                     options={"maxiter": MAXITER, "ftol": 1e-13, "gtol": 1e-10})
        rel = abs(float(r.fun) - e0[U]) / abs(e0[U])
        rows.append(dict(src=src, arm=arm, U=U, depth=L, seed=s, rel_old=rel_old, rel_new=rel,
                         abs_diff=abs(rel - rel_old), nfev=r.nfev))
    df = pd.DataFrame(rows); df.to_csv(OUT / "gate_2x3_rerun.csv", index=False)
    print(f"G5 reran {len(df)} runs in {time.time() - t0:.0f}s")
    print(f"   per-run |delta rel_error|: max {df.abs_diff.max():.2e}, median {df.abs_diff.median():.2e}, "
          f"runs > 1e-6: {(df.abs_diff > 1e-6).sum()} / {len(df)}")
    cell = df.groupby(["src", "arm", "U", "depth"]).agg(old=("rel_old", "median"), new=("rel_new", "median"))
    cell["d"] = (cell.old - cell.new).abs()
    print(f"   per-cell median |delta|: max {cell.d.max():.2e}; cells > 1e-6: {(cell.d > 1e-6).sum()} / {len(cell)}")
    if (cell.d > 1e-6).any():
        print(cell[cell.d > 1e-6].to_string())
    g5 = (df.abs_diff <= 1e-6).all() or (cell.d <= 1e-6).all()
    print("G5", "PASSED" if g5 else "FAILED")
    # the paper's headline at 2x3, recomputed from the rerun
    m = df[df.src == "phase1"].pivot_table(index=["U", "depth"], columns="arm", values="rel_new", aggfunc="median")
    m = m[m.index.get_level_values(0) > 0]
    print(f"   sandwich worse than hf (median) in {(m.sandwich > m.hf).sum()} of {len(m)} cells with U>0")


if __name__ == "__main__":
    main()
