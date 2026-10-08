"""Stage 6C: Stage 6A with tight optimiser tolerances (design in README, 'Stage 6C').

The Stage-6A runs stopped on L-BFGS-B's default relative-reduction test (ftol ~ 2.2e-9), not at stationary
points (final gradient norms 4.5e-4 to 1e-2). Here both starts run until progress stops at machine precision:
ftol = 1e-15, gtol = 1e-10, up to 20000 iterations, n = 64 and 100, 11 problems x 10 seeds x 2 arms = 440 runs.
L-BFGS-B's iterates do not depend on ftol/gtol, so each run follows the Stage-2/6A path and simply goes on.
The errors after 150, 1000 and 5000 iterations are recorded on the way (exact energy at that iterate).
Usage: python stage6c.py --workers 16   -> ../results/stage6c.csv (+ final angles in stage6c_x.jsonl)
Extension (README, 'Stage 6C extension'): python stage6c.py --sizes 32,20,16,12,8 --tag small
                                          -> ../results/stage6c_small.csv, same rules and tolerances.
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, SEEDS, exact_energy, initial_point

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(RES, "stage6c.csv")
XOUT = os.path.join(RES, "stage6c_x.jsonl")
MAX_ITER, FTOL, GTOL = 20000, 1e-15, 1e-10
CHECK = (150, 1000, 5000)
FIELDS = ["run_key", "model", "param", "delta", "n_qubits", "arm", "seed", "max_iter", "E_init", "final_energy",
          "exact_energy", "rel_error_pct", "err_150", "err_1000", "err_5000", "n_iter", "n_fev", "hit_cap",
          "grad_norm", "grad_max", "opt_message", "wall_time_s"]


def key(m, p, d, n, arm, seed):
    return f"S6C|{m}|p{p:g}|d{'na' if d is None else f'{d:g}'}|n{n}|{arm}|s{seed}"


def build_tasks(sizes=(100, 64)):
    t = []
    for arm in ("plain", "hadamard"):                 # slow arm first, large n first
        for n in sizes:
            for (m, p, d) in PROBLEMS:
                for seed in SEEDS:
                    t.append((m, p, d, n, arm, seed))
    return t


def run_one(task):
    m, p, d, n, arm, seed = task
    k = key(*task)
    try:
        from scipy.optimize import minimize
        from mps_vqe import MPSAnsatzEnergy
        t0 = time.time()
        sim = MPSAnsatzEnergy(m, n, p, d, arm == "hadamard")
        E0 = exact_energy(m, n, p, d)
        err = lambda e: 100 * abs(e - E0) / abs(E0)

        def fg(v):
            e, g = sim.value_and_grad(np.asarray(v, dtype=float))
            return float(e), np.asarray(g, dtype=float)

        x0 = initial_point(n, seed)
        E_init = fg(x0)[0]
        seen = {"it": 0}
        at = {}

        def cb(xk):
            seen["it"] += 1
            if seen["it"] in CHECK:
                at[seen["it"]] = err(fg(xk)[0])

        res = minimize(fg, x0, method="L-BFGS-B", jac=True, callback=cb,
                       options={"maxiter": MAX_ITER, "maxfun": 3 * MAX_ITER, "ftol": FTOL, "gtol": GTOL})
        nit = int(res.get("nit", MAX_ITER))
        g = fg(res.x)[1]
        for c in CHECK:                               # stopped earlier: the error stays at the final value
            at.setdefault(c, err(float(res.fun)))
        row = {"run_key": k, "model": m, "param": p, "delta": "" if d is None else d, "n_qubits": n, "arm": arm,
               "seed": seed, "max_iter": MAX_ITER, "E_init": E_init, "final_energy": float(res.fun),
               "exact_energy": E0, "rel_error_pct": err(float(res.fun)), "err_150": at[150], "err_1000": at[1000],
               "err_5000": at[5000], "n_iter": nit, "n_fev": int(res.nfev), "hit_cap": nit >= MAX_ITER,
               "grad_norm": float(np.linalg.norm(g)), "grad_max": float(np.abs(g).max()),
               "opt_message": str(res.message).replace("\n", " "), "wall_time_s": time.time() - t0}
        return row, res.x.tolist()
    except Exception as exc:                          # noqa: BLE001
        nan = float("nan")
        return ({"run_key": k, "model": m, "param": p, "delta": "" if d is None else d, "n_qubits": n, "arm": arm,
                 "seed": seed, "max_iter": MAX_ITER, "E_init": nan, "final_energy": nan, "exact_energy": nan,
                 "rel_error_pct": nan, "err_150": nan, "err_1000": nan, "err_5000": nan, "n_iter": 0, "n_fev": 0,
                 "hit_cap": False, "grad_norm": nan, "grad_max": nan,
                 "opt_message": f"ERROR {type(exc).__name__}: {exc}", "wall_time_s": nan}, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--sizes", default="100,64")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global OUT, XOUT
    if a.tag:
        OUT = os.path.join(RES, f"stage6c_{a.tag}.csv"); XOUT = os.path.join(RES, f"stage6c_{a.tag}_x.jsonl")
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh) if not r["opt_message"].startswith("ERROR")}
    tasks = [t for t in build_tasks(tuple(int(x) for x in a.sizes.split(","))) if key(*t) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, open(XOUT, "a") as fx, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, (r, x) in enumerate(pool.imap_unordered(run_one, tasks), 1):
            w.writerow(r); fh.flush()
            if x is not None:
                fx.write(json.dumps({"run_key": r["run_key"], "x": x}) + "\n"); fx.flush()
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(tasks)}] n={r['n_qubits']} {r['model']} p={r['param']} "
                  f"d={r['delta']} {r['arm']} s{r['seed']}: err={r['rel_error_pct']:.6f}% nit={r['n_iter']} "
                  f"|g|={r['grad_norm']:.1e}", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
