"""
Rerun the 3x4 runs that stopped at the 200-iteration cap with a higher limit (PREREGISTRATION.md, amendment 1).

    python rerun_capped.py --out OUT --keys "3x4|U4|sandwich|L6|s0,..." [--maxiter 1000] [--check-iter 200]
                           [--backend torch --device cuda:0] [--hours H]

Everything except maxiter is taken from run_scale24.py unchanged (engine, arms, initial angles, ftol, gtol, E0), so the
first 200 iterations follow the original path on the same backend. Each row records the energy after --check-iter
iterations (to compare with the stored capped run), the final energy and the final angles. Resumable, one row per run.
run_scale24.py itself is left byte-identical to the version that produced the original 375 runs.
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
sys.path.insert(0, str(HERE))
import run_scale24 as rs

FIELDS = rs.FIELDS + ["maxiter", "check_iter", "E_at_check", "params"]


def parse_key(key):
    lat, u, arm, l, s = key.split("|")
    assert lat == "3x4" and u[0] == "U" and l[0] == "L" and s[0] == "s", key
    return float(u[1:]), arm, int(l[1:]), int(s[1:])


def rerun(E, out: Path, keys, maxiter, check_iter, TH=None, deadline=None):
    us = sorted({parse_key(k)[0] for k in keys})
    e0 = rs.e0_table(E, out, us)
    f = out / "reruns.csv"; done = set()
    if f.exists():
        with open(f) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)}
    else:
        with open(f, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
    host = f"{platform.node()}|{os.cpu_count()}cpu|{'torch-' + str(TH.dev) if TH else 'numpy'}"
    for key in keys:
        if key in done:
            continue
        if deadline and time.time() > deadline:
            rs.log("deadline reached, stopping (resumable)"); return
        U, arm, L, s = parse_key(key)
        psi0, fobj = rs.make_objective(E, arm, U, s, L, TH)
        E_ref = fobj(np.zeros(2 * L))[0]
        p0 = np.random.default_rng(s).uniform(-0.5, 0.5, 2 * L)      # identical to run_scale24.runs
        seen = {"k": 0, "E": float("nan")}

        def cb(intermediate_result):
            seen["k"] += 1
            if seen["k"] == check_iter:
                seen["E"] = float(intermediate_result.fun)

        t0 = time.time()
        r = minimize(fobj, p0, jac=True, method="L-BFGS-B", callback=cb,
                     options={"maxiter": maxiter, "ftol": rs.FTOL, "gtol": rs.GTOL})
        fb = float(r.fun)
        assert fb >= e0[U] - 1e-8, f"E_vqe below E0 at {key}"
        row = dict(run_key=key, lattice="3x4", n_qubits=24, U=U, arm=arm, depth=L, seed=s, E0=e0[U],
                   E_ref=E_ref, E_vqe=fb, rel_error=abs(fb - e0[U]) / abs(e0[U]),
                   rel_init=abs(E_ref - e0[U]) / abs(e0[U]), nfev=int(r.nfev), nit=int(r.nit),
                   converged=bool(r.success), hit_cap=int(r.nit) >= maxiter, status=str(r.message)[:60],
                   wall_s=round(time.time() - t0, 1), host=host, numpy=np.__version__, scipy=scipy.__version__,
                   maxiter=maxiter, check_iter=check_iter, E_at_check=seen["E"],
                   params=json.dumps([float(x) for x in np.asarray(r.x)]))
        with open(f, "a", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writerow(row)
        rs.log(f"{key}  rel {row['rel_error']:.3e}  E@{check_iter} {seen['E']:.12f}  nit {row['nit']}  "
               f"{'conv' if r.success else ('CAP' if row['hit_cap'] else 'stop')}  {row['wall_s']}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", required=True, help="comma-separated run keys, run in this order")
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--check-iter", type=int, default=rs.MAXITER)
    ap.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--hours", type=float, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T0 = time.time(); E = rs.engine(); TH = None
    if a.backend == "torch":
        from hva_torch import TorchHVA
        TH = TorchHVA(E, a.device); rs.log(f"torch backend on {TH.dev}")
    rerun(E, out, a.keys.split(","), a.maxiter, a.check_iter, TH,
          deadline=T0 + 3600 * a.hours if a.hours else None)


if __name__ == "__main__":
    main()
