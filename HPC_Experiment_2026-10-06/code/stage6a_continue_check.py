"""Independent-review check of Stage 6A (2026-10-08), kept for traceability; results in results/stage6a_continuation_check.json.
Reproduce a Stage-6A normal-start run (default L-BFGS-B tolerances, maxiter 5000), then
(1) Hessian spectrum at the stop point (central FD of the exact gradient), optional;
(2) continue from the stop point with tight tolerances (ftol 1e-15, gtol 1e-10) and log the error."""
import sys, json, time, argparse
sys.dont_write_bytecode = True
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from mps_vqe import MPSAnsatzEnergy
from common import initial_point, exact_energy

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("param", type=float); ap.add_argument("delta")
ap.add_argument("n", type=int); ap.add_argument("seed", type=int)
ap.add_argument("--arm", default="plain"); ap.add_argument("--maxiter", type=int, default=5000)
ap.add_argument("--hess", action="store_true"); ap.add_argument("--contiter", type=int, default=8000)
a = ap.parse_args()
d = None if a.delta == "none" else float(a.delta)
sim = MPSAnsatzEnergy(a.model, a.n, a.param, d, a.arm == "hadamard")
E0 = exact_energy(a.model, a.n, a.param, d)
err = lambda e: 100 * abs(e - E0) / abs(E0)
last = {}
def fg(v):
    e, g = sim.value_and_grad(np.asarray(v, float)); last["e"] = float(e); return float(e), np.asarray(g, float)
tag = f"{a.model}_{a.param:g}_{a.delta}_n{a.n}_s{a.seed}_{a.arm}"
out = {"tag": tag}
t0 = time.time()
x0 = initial_point(a.n, a.seed)
r1 = minimize(fg, x0, method="L-BFGS-B", jac=True, options={"maxiter": a.maxiter})
g1 = fg(r1.x)[1]
out["default"] = dict(err=err(r1.fun), nit=int(r1.nit), msg=str(r1.message), gnorm=float(np.linalg.norm(g1)),
                      gmax=float(np.abs(g1).max()), t=time.time() - t0)
print(tag, "default:", out["default"], flush=True)
np.save(f"x_{tag}.npy", r1.x)
if a.hess:
    t1 = time.time(); h = 1e-4; P = r1.x.size; H = np.zeros((P, P))
    for j in range(P):
        e = np.zeros(P); e[j] = h
        H[:, j] = (fg(r1.x + e)[1] - fg(r1.x - e)[1]) / (2 * h)
    H = 0.5 * (H + H.T); w, V = np.linalg.eigh(H)
    out["hess"] = dict(lowest=w[:6].tolist(), n_neg=int((w < -1e-6).sum()), highest=float(w[-1]), t=time.time() - t1)
    print(tag, "hess:", out["hess"], flush=True)
    # step along the most negative direction: does the energy go down?
    v = V[:, 0]
    out["neg_dir_probe"] = {f"{s:g}": err(fg(r1.x + s * v)[0]) - err(r1.fun) for s in (0.01, 0.03, 0.1, 0.3)}
    print(tag, "neg-dir probe (delta err pct-points):", out["neg_dir_probe"], flush=True)
traj = []
def cb(xk):
    it = len(traj) + 1
    traj.append(last["e"])
    if it % 250 == 0:
        print(tag, f"cont it {it}: err {err(last['e']):.6g}", flush=True)
t2 = time.time()
r2 = minimize(fg, r1.x, method="L-BFGS-B", jac=True, callback=cb,
              options={"maxiter": a.contiter, "ftol": 1e-15, "gtol": 1e-10, "maxfun": 10 * a.contiter})
g2 = fg(r2.x)[1]
out["tight"] = dict(err=err(r2.fun), nit=int(r2.nit), msg=str(r2.message), gnorm=float(np.linalg.norm(g2)),
                    t=time.time() - t2, err_at=[(i, err(traj[i - 1])) for i in (100, 250, 500, 1000, 2000, 4000, 8000) if i <= len(traj)])
print(tag, "tight:", out["tight"], flush=True)
json.dump(out, open(f"res_{tag}.json", "w"), indent=1)
