"""Stage 1: statevector VQE (8-20 qubits) on the local machine.

Arms (same initial angles for every arm of a given seed):
  plain             RealAmplitudes from |0...0>                       (A, normal start)
  hadamard          Hadamard on every qubit, then RealAmplitudes       (B, Hadamard start)
  aqft2frac_before  AQFT2Frac (approx_k=2, alpha=0.5) then RealAmpl.   (check 1, n=8 only)
  plain, 1000 iterations at n=12 and 16                               (check 2)

Usage:  python stage1_statevector.py --workers 4 [--sizes 8 12 16 20]
Results are appended to ../results/stage1_statevector.csv; finished runs are skipped
on restart.
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PROBLEMS, SEEDS, N_LAYERS, RESULT_FIELDS, pauli_terms, exact_energy,
                    initial_point, run_key)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "stage1_statevector.csv")


def build_tasks(sizes):
    tasks = []
    for n in sorted(sizes):
        for (model, param, delta) in PROBLEMS:
            for seed in SEEDS:
                for arm in ("plain", "hadamard"):
                    tasks.append((model, param, delta, n, arm, seed, 150))
                if n == 8:
                    tasks.append((model, param, delta, n, "aqft2frac_before", seed, 150))
                if n in (12, 16):
                    tasks.append((model, param, delta, n, "plain", seed, 1000))
    return tasks


def run_one(task):
    import numpy as np
    import pennylane as qml
    from pennylane import numpy as pnp
    from scipy.optimize import minimize
    import scipy, importlib.metadata as md

    model, param, delta, n, arm, seed, max_iter = task
    t0 = time.time()
    P = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    coeffs, ops = [], []
    for c, factors in pauli_terms(model, n, param, delta):
        op = P[factors[0][0]](factors[0][1])
        for p, w in factors[1:]:
            op = op @ P[p](w)
        coeffs.append(c)
        ops.append(op)
    H = qml.Hamiltonian(coeffs, ops)
    wires = list(range(n))

    def qft_core(approx_k=2, alpha=0.5):          # notebook _qft_core, swaps=True
        for j in range(n):
            qml.Hadamard(wires=wires[j])
            for k in range(j + 1, n):
                d = k - j
                if approx_k is not None and d > approx_k:
                    continue
                qml.ControlledPhaseShift(alpha * np.pi / (2 ** d), wires=[wires[k], wires[j]])
        for i in range(n // 2):
            qml.SWAP(wires=[wires[i], wires[n - 1 - i]])

    def real_amplitudes(p):                        # notebook real_amplitudes, linear
        idx = 0
        for _ in range(N_LAYERS):
            for w in wires:
                qml.RY(p[idx], wires=w); idx += 1
            for i in range(n - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])
        for w in wires:
            qml.RY(p[idx], wires=w); idx += 1

    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev, diff_method="adjoint")
    def cost(p):
        if arm == "hadamard":
            for w in wires:
                qml.Hadamard(wires=w)
        elif arm == "aqft2frac_before":
            qft_core()
        real_amplitudes(p)
        return qml.expval(H)

    grad = qml.grad(cost)
    f = lambda v: float(cost(pnp.array(v, requires_grad=False)))
    jac = lambda v: np.array(grad(pnp.array(v, requires_grad=True)), dtype=float)
    x0 = initial_point(n, seed)
    E_init = f(x0)
    res = minimize(f, np.array(x0, dtype=float), method="L-BFGS-B", jac=jac,
                   options={"maxiter": max_iter})
    E0 = exact_energy(model, n, param, delta)
    ab = abs(float(res.fun) - E0)
    nit = int(res.get("nit", max_iter))
    return {
        "run_key": run_key("S1", model, param, delta, n, arm, seed, max_iter),
        "stage": "S1", "simulator": "lightning.qubit(adjoint)", "model": model,
        "param": param, "delta": "" if delta is None else delta, "n_qubits": n, "arm": arm,
        "seed": seed, "max_iter": max_iter, "n_params": len(x0), "E_init": E_init,
        "final_energy": float(res.fun), "exact_energy": E0, "abs_error": ab,
        "rel_error_pct": 100.0 * ab / abs(E0), "n_iter": nit, "n_fev": int(res.nfev),
        "hit_cap": nit >= max_iter, "opt_message": str(res.message).replace("\n", " "),
        "wall_time_s": time.time() - t0,
        "versions": f"pennylane {qml.__version__}; lightning {md.version('pennylane_lightning')};"
                    f" scipy {scipy.__version__}; numpy {np.__version__}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 20])
    a = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)}
    tasks = [t for t in build_tasks(a.sizes) if run_key("S1", *t[:6], t[6]) not in done]
    print(f"{time.strftime('%H:%M:%S')} {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            w.writerow(row); fh.flush()
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(tasks)}] n={row['n_qubits']} "
                  f"{row['model']} p={row['param']} d={row['delta']} {row['arm']} "
                  f"it{row['max_iter']} s{row['seed']}: err={row['rel_error_pct']:.5f}% "
                  f"nit={row['n_iter']} {row['wall_time_s']:.1f}s", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
