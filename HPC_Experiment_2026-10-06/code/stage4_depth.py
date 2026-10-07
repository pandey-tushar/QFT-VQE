"""Stage 4: deeper circuits and MPS compression.

Each run optimises RealAmplitudes with L layers (L+1 rotation layers, L CNOT ladders) with
L-BFGS-B from the EXP-029 initial-angle rule, simulated by `mps_compress.CompressedAnsatz`:
  exact            no truncation (bond 2^L), exact autograd gradient
  svd  (chi)       optimal SVD truncation to chi after every ladder; adjoint gradient with the
                   backward state capped at 2*chi
  cutoff (eps,cap) adaptive truncation (discarded weight <= eps per bond, bond <= cap);
                   adjoint gradient with backward cap 2*cap
For compressed runs the final angles are re-evaluated with the exact simulator, so the
reported error is always the error of the true circuit state.

Usage: python stage4_depth.py --workers 16 [--pilot]
Results: ../results/stage4_depth.csv; final angles: ../results/stage4_params/<key>.npy
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import exact_energy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "stage4_depth.csv")
PDIR = os.path.join(HERE, "..", "results", "stage4_params")

PROBLEMS4 = [("TFIM", 0.5, None), ("TFIM", 1.0, None),
             ("KitaevChain", 0.5, 0.5), ("KitaevChain", 1.0, 0.5)]
SEEDS4 = [0, 1, 2, 3, 4]
MAX_ITER = 500
FIELDS = ["run_key", "model", "param", "delta", "n_qubits", "layers", "arm", "seed", "method",
          "chi", "eps", "max_iter", "n_params", "E_init", "E_reported", "E_true", "exact_energy",
          "rel_error_pct", "rel_error_reported_pct", "n_iter", "n_fev", "hit_cap",
          "opt_message", "max_bond", "wall_time_s", "eval_time_s"]


def key(t):
    model, param, delta, n, L, arm, seed, method, chi, eps, it = t
    d = "na" if delta is None else f"{delta:g}"
    c = f"chi{chi}" if chi else "chiNA"
    e = f"eps{eps:g}" if eps else "epsNA"
    return f"S4|{model}|p{param:g}|d{d}|n{n}|L{L}|{arm}|s{seed}|{method}|{c}|{e}|it{it}"


def build_tasks(pilot=False):
    t = []
    sizes = [100] if pilot else [100, 32]
    for n in sizes:
        for (m, p, d) in PROBLEMS4:
            for seed in (SEEDS4[:1] if pilot else SEEDS4):
                for arm in ("plain", "hadamard"):
                    for L in (2, 4, 6):
                        t.append((m, p, d, n, L, arm, seed, "exact", None, None, MAX_ITER))
                    for chi in (16, 32):
                        t.append((m, p, d, n, 6, arm, seed, "svd", chi, None, MAX_ITER))
                    t.append((m, p, d, n, 6, arm, seed, "cutoff", 64, 1e-6, MAX_ITER))
                    t.append((m, p, d, n, 8, arm, seed, "svd", 32, None, MAX_ITER))
    # heaviest first for load balance
    cost = {"exact": lambda L: 2 ** L, "svd": lambda L: 64, "cutoff": lambda L: 64}
    t.sort(key=lambda x: -(x[3] * cost[x[7]](x[4]) * (x[4] + 1)))
    return t


def run_one(task):
    """Run one task; a failure is recorded as a row (opt_message starts with ERROR)
    instead of stopping the whole pool."""
    try:
        return _run_one(task)
    except Exception as exc:                      # noqa: BLE001
        import traceback
        model, param, delta, n, L, arm, seed, method, chi, eps, max_iter = task
        nan = float("nan")
        return {"run_key": key(task), "model": model, "param": param,
                "delta": "" if delta is None else delta, "n_qubits": n, "layers": L, "arm": arm,
                "seed": seed, "method": method, "chi": "" if chi is None else chi,
                "eps": "" if eps is None else eps, "max_iter": max_iter, "n_params": "",
                "E_init": nan, "E_reported": nan, "E_true": nan, "exact_energy": nan,
                "rel_error_pct": nan, "rel_error_reported_pct": nan, "n_iter": 0, "n_fev": 0,
                "hit_cap": False, "max_bond": "", "wall_time_s": nan, "eval_time_s": nan,
                "opt_message": "ERROR " + "".join(traceback.format_exception_only(type(exc), exc)).strip()}


def _run_one(task):
    import numpy as np
    from scipy.optimize import minimize
    from mps_compress import CompressedAnsatz, n_params

    model, param, delta, n, L, arm, seed, method, chi, eps, max_iter = task
    t0 = time.time()
    had = arm == "hadamard"
    sim = CompressedAnsatz(model, n, param, delta, L, had, method=method, chi=chi, eps=eps)
    if method == "exact":
        def fg(v):
            e, g = sim.value_and_grad(np.asarray(v, dtype=float))
            return float(e), np.asarray(g, dtype=float)
    else:
        def fg(v):
            return sim.value_and_grad_adjoint(v, chi_back=2 * chi)
    x0 = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=n_params(n, L)) * 0.1
    E_init = fg(x0)[0]
    res = minimize(fg, x0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
    t1 = time.time()
    if method == "exact":
        E_true = float(res.fun)
        max_bond = 2 ** L
    else:
        st = CompressedAnsatz(model, n, param, delta, L, had, method=method, chi=chi, eps=eps)
        st.state(res.x)
        max_bond = st.stats["max_bond"]
        E_true = float(CompressedAnsatz(model, n, param, delta, L, had).energy(res.x))
    E0 = exact_energy(model, n, param, delta)
    os.makedirs(PDIR, exist_ok=True)
    k = key(task)
    np.save(os.path.join(PDIR, k.replace("|", "_") + ".npy"), res.x)
    nit = int(res.get("nit", max_iter))
    return {"run_key": k, "model": model, "param": param, "delta": "" if delta is None else delta,
            "n_qubits": n, "layers": L, "arm": arm, "seed": seed, "method": method,
            "chi": "" if chi is None else chi, "eps": "" if eps is None else eps,
            "max_iter": max_iter, "n_params": len(x0), "E_init": E_init,
            "E_reported": float(res.fun), "E_true": E_true, "exact_energy": E0,
            "rel_error_pct": 100 * abs(E_true - E0) / abs(E0),
            "rel_error_reported_pct": 100 * abs(float(res.fun) - E0) / abs(E0),
            "n_iter": nit, "n_fev": int(res.nfev), "hit_cap": nit >= max_iter,
            "opt_message": str(res.message).replace("\n", " "), "max_bond": max_bond,
            "wall_time_s": t1 - t0, "eval_time_s": time.time() - t1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)
                    if not r["opt_message"].startswith("ERROR")}     # errors are retried
    tasks = [t for t in build_tasks(a.pilot) if key(t) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            w.writerow(r); fh.flush()
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(tasks)}] n={r['n_qubits']} L={r['layers']} "
                  f"{r['model']} p={r['param']} d={r['delta']} {r['arm']} s{r['seed']} {r['method']}"
                  f"{r['chi']}: err={r['rel_error_pct']:.5f}% (reported {r['rel_error_reported_pct']:.5f}%) "
                  f"nit={r['n_iter']} {r['wall_time_s']:.0f}s+{r['eval_time_s']:.0f}s", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
