"""Stage 2: exact-MPS VQE at 32, 64 and 100 qubits (plus 16 and 20 to overlap Stage 1).

Same problems, seeds, initial angles, optimiser (L-BFGS-B, 150 iterations) and arms
(plain, hadamard) as Stage 1. Gradients are exact (autograd through the MPS).

Usage:  python stage2_mps.py --workers 16 [--sizes 16 20 32 64 100]
Results are appended to ../results/stage2_mps.csv; finished runs are skipped on restart.

Stage 3 (Check 2 at large n) reuses this runner:
        python stage2_mps.py --stage S3 --arms plain --max-iter 1000 --sizes 32 64 100 \
                             --out ../results/stage3_check2_large.csv
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, SEEDS, RESULT_FIELDS, exact_energy, initial_point, run_key

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "stage2_mps.csv")


def build_tasks(sizes, arms=("plain", "hadamard"), max_iter=150, stage="S2"):
    tasks = []
    for n in sorted(sizes, reverse=True):       # largest first: best load balance
        for (model, param, delta) in PROBLEMS:
            for seed in SEEDS:
                for arm in arms:
                    tasks.append((model, param, delta, n, arm, seed, max_iter, stage))
    return tasks


def run_one(task):
    import numpy as np, scipy, autograd, importlib.metadata as md
    from scipy.optimize import minimize
    from mps_vqe import MPSAnsatzEnergy

    model, param, delta, n, arm, seed, max_iter, stage = task
    t0 = time.time()
    sim = MPSAnsatzEnergy(model, n, param, delta, hadamard_start=(arm == "hadamard"))

    def fg(v):
        e, g = sim.value_and_grad(np.asarray(v, dtype=float))
        return float(e), np.asarray(g, dtype=float)

    x0 = initial_point(n, seed)
    E_init = fg(x0)[0]
    res = minimize(fg, np.array(x0, dtype=float), method="L-BFGS-B", jac=True,
                   options={"maxiter": max_iter})
    E0 = exact_energy(model, n, param, delta)
    ab = abs(float(res.fun) - E0)
    nit = int(res.get("nit", max_iter))
    return {
        "run_key": run_key(stage, model, param, delta, n, arm, seed, max_iter),
        "stage": stage, "simulator": "exact MPS chi=4 (autograd)", "model": model,
        "param": param, "delta": "" if delta is None else delta, "n_qubits": n, "arm": arm,
        "seed": seed, "max_iter": max_iter, "n_params": len(x0), "E_init": E_init,
        "final_energy": float(res.fun), "exact_energy": E0, "abs_error": ab,
        "rel_error_pct": 100.0 * ab / abs(E0), "n_iter": nit, "n_fev": int(res.nfev),
        "hit_cap": nit >= max_iter, "opt_message": str(res.message).replace("\n", " "),
        "wall_time_s": time.time() - t0,
        "versions": f"autograd {md.version('autograd')}; scipy {scipy.__version__};"
                    f" numpy {np.__version__}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 20, 32, 64, 100])
    ap.add_argument("--arms", nargs="+", default=["plain", "hadamard"])
    ap.add_argument("--max-iter", type=int, default=150)
    ap.add_argument("--stage", default="S2")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out = a.out
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)}
    tasks = [t for t in build_tasks(a.sizes, a.arms, a.max_iter, a.stage)
             if run_key(t[7], *t[:6], t[6]) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            w.writerow(row); fh.flush()
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(tasks)}] n={row['n_qubits']} "
                  f"{row['model']} p={row['param']} d={row['delta']} {row['arm']} "
                  f"s{row['seed']}: err={row['rel_error_pct']:.5f}% nit={row['n_iter']} "
                  f"{row['wall_time_s']:.1f}s", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
