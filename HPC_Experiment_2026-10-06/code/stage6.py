"""Stage 6: the colleague's requests (design in README, 'Stage 6').

6B  initialisation controls at n = 16, 32, 64, 100 (150 iterations):
      wide        |0> start, every angle U(-pi, pi)          (the archival EXP-001 rule)
      wide_had    Hadamard start, every angle U(-pi, pi)
      wide_first  |0> start, first layer U(-pi, pi), other layers U(-0.1pi, 0.1pi) as in Stage 2
      minus       |0> start, first layer shifted by -pi/2 (= the product state |-...->), other angles as in Stage 2
6A  normal start (|0>, small angles) with up to 5000 iterations at n = 64, 100.
All draws use numpy default_rng(seed), as in Stages 1-2, so the arms pair by seed. Exact MPS (bond 4), open chains.
Usage: python stage6.py --workers 16   -> ../results/stage6.csv
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, SEEDS, exact_energy, initial_point

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "stage6.csv")
FIELDS = ["run_key", "stage", "model", "param", "delta", "n_qubits", "arm", "seed", "max_iter", "E_init",
          "final_energy", "exact_energy", "rel_error_pct", "n_iter", "n_fev", "hit_cap", "grad_norm",
          "opt_message", "wall_time_s"]


def start_point(arm, n, seed):
    """Initial angles and whether a Hadamard layer is prepended, for each arm."""
    small = initial_point(n, seed)                                   # U(-0.1pi, 0.1pi), the Stage-2 rule
    wide = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=small.size)
    if arm == "plain":
        return small, False
    if arm == "wide":
        return wide, False
    if arm == "wide_had":
        return wide, True
    if arm == "wide_first":
        x = small.copy(); x[:n] = wide[:n]
        return x, False
    if arm == "minus":
        x = small.copy(); x[:n] -= np.pi / 2
        return x, False
    raise ValueError(arm)


def key(stage, m, p, d, n, arm, seed, it):
    return f"{stage}|{m}|p{p:g}|d{'na' if d is None else f'{d:g}'}|n{n}|{arm}|s{seed}|it{it}"


def build_tasks():
    t = []
    for n in (100, 64, 32, 16):
        for (m, p, d) in PROBLEMS:
            for seed in SEEDS:
                for arm in ("wide", "wide_had", "wide_first", "minus"):
                    t.append(("S6B", m, p, d, n, arm, seed, 150))
    for n in (100, 64):
        for (m, p, d) in PROBLEMS:
            for seed in SEEDS:
                t.append(("S6A", m, p, d, n, "plain", seed, 5000))
    return t


def run_one(task):
    stage, m, p, d, n, arm, seed, max_iter = task
    k = key(*task)
    try:
        from scipy.optimize import minimize
        from mps_vqe import MPSAnsatzEnergy
        t0 = time.time()
        x0, had = start_point(arm, n, seed)
        sim = MPSAnsatzEnergy(m, n, p, d, had)

        def fg(v):
            e, g = sim.value_and_grad(np.asarray(v, dtype=float))
            return float(e), np.asarray(g, dtype=float)

        E_init = fg(x0)[0]
        res = minimize(fg, x0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
        E0 = exact_energy(m, n, p, d)
        nit = int(res.get("nit", max_iter))
        return {"run_key": k, "stage": stage, "model": m, "param": p, "delta": "" if d is None else d, "n_qubits": n,
                "arm": arm, "seed": seed, "max_iter": max_iter, "E_init": E_init, "final_energy": float(res.fun),
                "exact_energy": E0, "rel_error_pct": 100 * abs(float(res.fun) - E0) / abs(E0), "n_iter": nit,
                "n_fev": int(res.nfev), "hit_cap": nit >= max_iter, "grad_norm": float(np.linalg.norm(fg(res.x)[1])),
                "opt_message": str(res.message).replace("\n", " "), "wall_time_s": time.time() - t0}
    except Exception as exc:                      # noqa: BLE001
        nan = float("nan")
        return {"run_key": k, "stage": stage, "model": m, "param": p, "delta": "" if d is None else d, "n_qubits": n,
                "arm": arm, "seed": seed, "max_iter": max_iter, "E_init": nan, "final_energy": nan, "exact_energy": nan,
                "rel_error_pct": nan, "n_iter": 0, "n_fev": 0, "hit_cap": False, "grad_norm": nan,
                "opt_message": f"ERROR {type(exc).__name__}: {exc}", "wall_time_s": nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh) if not r["opt_message"].startswith("ERROR")}
    tasks = [t for t in build_tasks() if key(*t) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            w.writerow(r); fh.flush()
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(tasks)}] {r['stage']} n={r['n_qubits']} {r['model']} "
                  f"p={r['param']} d={r['delta']} {r['arm']} s{r['seed']}: err={r['rel_error_pct']:.5f}% "
                  f"nit={r['n_iter']}", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
