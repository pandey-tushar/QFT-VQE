"""Stage 5A: the Hadamard-start comparison on closed chains (rings).

Same problems, seeds, initial angles, ansatz (RealAmplitudes, 2 layers, linear CNOT ladder)
and optimiser as Stages 1-3, but every Hamiltonian has the extra ring bond (n-1, 0).
Exact MPS simulation (bond 4) with the ring bond carried by extra MPO channels; exact ring
ground energies from `common.exact_energy_ring` (both fermion-parity sectors).

Runs: 11 problems x n = 8, 16, 32, 64, 100 x {normal, Hadamard} x seeds 0-9, 150 iterations;
plus the normal start with 1000 iterations at n = 32 and 100.
Usage: python stage5_ring.py --workers 16    -> ../results/stage5_ring.csv
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, SEEDS, RESULT_FIELDS, exact_energy_ring, initial_point, run_key

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "stage5_ring.csv")


def build_tasks():
    t = []
    for n in (100, 64, 32, 16, 8):
        for (m, p, d) in PROBLEMS:
            for seed in SEEDS:
                for arm in ("plain", "hadamard"):
                    t.append((m, p, d, n, arm, seed, 150))
                if n in (32, 100):
                    t.append((m, p, d, n, "plain", seed, 1000))
    t.sort(key=lambda x: -(x[3] * x[6]))
    return t


def run_one(task):
    import numpy as np
    from scipy.optimize import minimize
    from mps_compress import CompressedAnsatz
    m, p, d, n, arm, seed, max_iter = task
    k = run_key("S5", m, p, d, n, arm, seed, max_iter)
    try:
        t0 = time.time()
        sim = CompressedAnsatz(m, n, p, d, 2, arm == "hadamard", periodic=True)

        def fg(v):
            e, g = sim.value_and_grad(np.asarray(v, dtype=float))
            return float(e), np.asarray(g, dtype=float)

        x0 = initial_point(n, seed)
        E_init = fg(x0)[0]
        res = minimize(fg, x0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
        E0 = exact_energy_ring(m, n, p, d)
        ab = abs(float(res.fun) - E0)
        nit = int(res.get("nit", max_iter))
        return {"run_key": k, "stage": "S5", "simulator": "exact MPS chi=4, ring MPO (autograd)",
                "model": m, "param": p, "delta": "" if d is None else d, "n_qubits": n, "arm": arm,
                "seed": seed, "max_iter": max_iter, "n_params": len(x0), "E_init": E_init,
                "final_energy": float(res.fun), "exact_energy": E0, "abs_error": ab,
                "rel_error_pct": 100.0 * ab / abs(E0), "n_iter": nit, "n_fev": int(res.nfev),
                "hit_cap": nit >= max_iter, "opt_message": str(res.message).replace("\n", " "),
                "wall_time_s": time.time() - t0, "versions": "ring"}
    except Exception as exc:                      # noqa: BLE001
        nan = float("nan")
        return {"run_key": k, "stage": "S5", "simulator": "", "model": m, "param": p,
                "delta": "" if d is None else d, "n_qubits": n, "arm": arm, "seed": seed,
                "max_iter": max_iter, "n_params": "", "E_init": nan, "final_energy": nan,
                "exact_energy": nan, "abs_error": nan, "rel_error_pct": nan, "n_iter": 0,
                "n_fev": 0, "hit_cap": False, "opt_message": f"ERROR {type(exc).__name__}: {exc}",
                "wall_time_s": nan, "versions": "ring"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)
                    if not r["opt_message"].startswith("ERROR")}     # errors are retried
    tasks = [t for t in build_tasks() if run_key("S5", *t[:6], t[6]) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            w.writerow(r); fh.flush()
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(tasks)}] n={r['n_qubits']} {r['model']} "
                  f"p={r['param']} d={r['delta']} {r['arm']} it{r['max_iter']} s{r['seed']}: "
                  f"err={r['rel_error_pct']:.5f}% nit={r['n_iter']}", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
