"""
3x4 Fermi-Hubbard (24 qubits) runner for the pre-registered scale-up (PREREGISTRATION.md).

    python run_scale24.py --out OUT gate                     # 3x4 sanity checks + E0 for every U (cached)
    python run_scale24.py --out OUT runs --arms hf,product --us 4 --depths 6 --seeds 0
Resumable: finished run keys in OUT/runs.csv are skipped. One row per run, written as soon as it finishes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code"))
import hubbard_sector as hs

LX, LY = 3, 4
US = [0.0, 1.0, 2.0, 4.0, 8.0]
DEPTHS = [2, 4, 6]
SEEDS = [0, 1, 2, 3, 4]
MAXITER, FTOL, GTOL = 200, 1e-13, 1e-10          # identical to the 2x3 runs
FIELDS = ["run_key", "lattice", "n_qubits", "U", "arm", "depth", "seed", "E0", "E_ref", "E_vqe", "rel_error",
          "rel_init", "nfev", "nit", "converged", "hit_cap", "status", "wall_s", "host", "numpy", "scipy"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def engine():
    E = hs.build_engine(LX, LY)
    E["F"] = hs.ffft_lift(E)
    return E


def e0_table(E, out: Path, us=US):
    f = out / "e0.json"
    tab = json.loads(f.read_text()) if f.exists() else {}
    for U in us:
        if f"{U:g}" not in tab:
            t0 = time.time(); tab[f"{U:g}"] = hs.ground_energy(E, U, tol=1e-12)
            log(f"E0(U={U:g}) = {tab[f'{U:g}']:.12f}  ({time.time() - t0:.0f}s)")
            f.write_text(json.dumps(tab, indent=1))
    return {float(k): v for k, v in tab.items()}


def make_objective(E, arm, U, seed, L, TH):
    """(psi0, f) where f(p) -> (energy, gradient); numpy engine, or the torch engine if TH is given."""
    psi0, Happ = hs.make_arm(E, arm, U, seed, F=E["F"])
    if TH is None:
        return psi0, (lambda p: hs.energy_and_grad(E, psi0, Happ, p, L))
    t0 = TH.c(psi0); sw = arm == "sandwich"
    return psi0, (lambda p: TH.energy_and_grad(t0, U, p, L, sandwich=sw))


def torch_check(E, TH):
    """torch engine vs numpy engine at random parameters (pass < 1e-10)."""
    worst = 0.0; rng = np.random.default_rng(11)
    for arm, L in (("hf", 2), ("random", 6), ("sandwich", 6), ("product", 4)):
        p = rng.uniform(-0.6, 0.6, 2 * L)
        a = make_objective(E, arm, 2.0, 1, L, None)[1](p); b = make_objective(E, arm, 2.0, 1, L, TH)[1](p)
        d = max(abs(a[0] - b[0]), np.abs(a[1] - b[1]).max()); worst = max(worst, d)
        log(f"[T] torch vs numpy {arm:8s} L={L}: E {a[0]:.12f} / {b[0]:.12f}  max diff {d:.1e}")
    return worst < 1e-10


def gate(E, out: Path, TH=None):
    ok = True; F = E["F"]; nf = E["nf"]
    u = np.abs(F.conj().T @ F - np.eye(E["n"])).max(); log(f"[1] ||F^dag F - I||max = {u:.1e}"); ok &= u < 1e-10
    # FFFT as state preparation: the product state the FFFT maps to the 6 lowest plane waves
    M = E["U1"].conj().T
    ej = np.real(np.einsum("ij,ik,kj->j", M.conj(), E["T"], M)); S = sorted(np.argsort(ej)[:nf].tolist())
    prep = hs.frame_apply(F, hs.basis_state(E, S, S)); FS = hs.fermi_sea(E)
    ov = abs(np.vdot(FS.ravel(), prep.ravel()))
    clus = abs(np.vdot(FS.ravel(), hs.frame_apply(F, hs.reference(E, "product")).ravel()))
    log(f"[2] |<Fermi sea | FFFT|S,S>>| = {ov:.12f} (S = {S});  |<Fermi sea | FFFT|clustered>>| = {clus:.6f}")
    ok &= abs(1 - ov) < 1e-10
    e_free = 2 * float(np.sum(E["eps"][:nf]))
    for arm in ("hf", "sandwich"):
        psi0, Happ = hs.make_arm(E, arm, 0.0, F=F)
        e = hs.energy_and_grad(E, psi0, Happ, np.zeros(4), 2)[0]
        log(f"[3] U=0 theta=0 {arm:8s} E = {e:.12f}  free-fermion E = {e_free:.12f}"); ok &= abs(e - e_free) < 1e-9
    psi0, Happ = hs.make_arm(E, "random", 2.0, 1)
    pg = np.random.default_rng(0).uniform(-0.4, 0.4, 4); ga = hs.energy_and_grad(E, psi0, Happ, pg, 2)[1]
    gn = np.zeros(4); h = 1e-5
    for k in range(4):
        pp = pg.copy(); pp[k] += h; pm = pg.copy(); pm[k] -= h
        gn[k] = (hs.energy_and_grad(E, psi0, Happ, pp, 2)[0] - hs.energy_and_grad(E, psi0, Happ, pm, 2)[0]) / (2 * h)
    d = np.abs(ga - gn).max(); log(f"[4] max|analytic - finite-difference gradient| = {d:.1e}"); ok &= d < 1e-6
    e0 = e0_table(E, out, [0.0])
    log(f"[5] E0(U=0) - free-fermion E = {e0[0.0] - e_free:.1e}"); ok &= abs(e0[0.0] - e_free) < 1e-8
    if TH is not None:
        ok &= torch_check(E, TH)
    log("GATE", "PASSED" if ok else "FAILED")
    return ok


def runs(E, out: Path, arms, us, depths, seeds, TH=None, deadline=None):
    e0 = e0_table(E, out, us)
    f = out / "runs.csv"; done = set()
    if f.exists():
        with open(f) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)}
    else:
        with open(f, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
    host = f"{platform.node()}|{os.cpu_count()}cpu|{'torch-' + str(TH.dev) if TH else 'numpy'}"
    for U in us:
        for arm in arms:
            for L in depths:
                for s in seeds:
                    key = f"3x4|U{U:g}|{arm}|L{L}|s{s}"
                    if key in done:
                        continue
                    if deadline and time.time() > deadline:
                        log("deadline reached, stopping (resumable)"); return
                    psi0, fobj = make_objective(E, arm, U, s, L, TH)
                    E_ref = fobj(np.zeros(2 * L))[0]
                    p0 = np.random.default_rng(s).uniform(-0.5, 0.5, 2 * L)
                    t0 = time.time()
                    r = minimize(fobj, p0, jac=True, method="L-BFGS-B",
                                 options={"maxiter": MAXITER, "ftol": FTOL, "gtol": GTOL})
                    fb = float(r.fun)
                    assert fb >= e0[U] - 1e-8, f"E_vqe below E0 at {key}"
                    row = dict(run_key=key, lattice="3x4", n_qubits=24, U=U, arm=arm, depth=L, seed=s, E0=e0[U],
                               E_ref=E_ref, E_vqe=fb, rel_error=abs(fb - e0[U]) / abs(e0[U]),
                               rel_init=abs(E_ref - e0[U]) / abs(e0[U]), nfev=int(r.nfev), nit=int(r.nit),
                               converged=bool(r.success), hit_cap=int(r.nit) >= MAXITER, status=str(r.message)[:60], wall_s=round(time.time() - t0, 1),
                               host=host, numpy=np.__version__, scipy=scipy.__version__)
                    with open(f, "a", newline="") as fh:
                        csv.DictWriter(fh, FIELDS).writerow(row)
                    log(f"{key}  rel {row['rel_error']:.3e}  init {row['rel_init']:.3e}  nfev {row['nfev']}  "
                        f"{'conv' if r.success else ('CAP' if row['hit_cap'] else 'stop')}  {row['wall_s']}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "scale24"))
    ap.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    ap.add_argument("--device", default=None, help="torch device, e.g. cuda:1")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new runs after this many hours (0 = no limit)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gate")
    r = sub.add_parser("runs")
    r.add_argument("--arms", default="hf,product,sandwich,random,neel")
    r.add_argument("--us", default=",".join(f"{u:g}" for u in US))
    r.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    r.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T0 = time.time(); E = engine(); TH = None
    if a.backend == "torch":
        from hva_torch import TorchHVA
        TH = TorchHVA(E, a.device); log(f"torch backend on {TH.dev}")
    if a.cmd == "gate":
        sys.exit(0 if gate(E, out, TH) else 1)
    runs(E, out, a.arms.split(","), [float(x) for x in a.us.split(",")],
         [int(x) for x in a.depths.split(",")], [int(x) for x in a.seeds.split(",")], TH,
         deadline=T0 + 3600 * a.hours if a.hours else None)


if __name__ == "__main__":
    main()
