"""Does the better start depend on the direction of the CNOT ladder?

The experiment's ladder applies CNOT(0,1) first, then CNOT(1,2), ... ("forward"). Qiskit's default
RealAmplitudes ladder ("reverse_linear") applies them in the opposite order. This check runs both
ladders with both starts (|0...0> and |+...+>) at n = 12 qubits: 4 problems, seeds 0-4, the
experiment's initial-angle rule, L-BFGS-B with 150 iterations, state-vector simulation.
(Adapted from an independent reviewer's script; results/reverse_ladder_n12.csv.)

Usage: python reverse_ladder_check.py [n]
"""
import csv, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_LAYERS, exact_energy, initial_point, pauli_terms

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "reverse_ladder_n{n}.csv")
PROBS = [("TFIM", 1.0, None), ("TFIM", 2.0, None), ("KitaevChain", 2.0, 0.5), ("KitaevChain", 0.5, 0.5)]


def run(task):
    import pennylane as qml
    from pennylane import numpy as pnp
    from scipy.optimize import minimize
    model, param, delta, n, start, ladder, seed = task
    P = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    cs, ops = [], []
    for c, f in pauli_terms(model, n, param, delta):
        op = P[f[0][0]](f[0][1])
        for p, w in f[1:]:
            op = op @ P[p](w)
        cs.append(c); ops.append(op)
    H = qml.Hamiltonian(cs, ops)
    pairs = [(i, i + 1) for i in range(n - 1)]
    if ladder == "reverse":
        pairs = pairs[::-1]

    @qml.qnode(qml.device("lightning.qubit", wires=n), diff_method="adjoint")
    def cost(p):
        if start == "plus":
            for w in range(n):
                qml.Hadamard(wires=w)
        idx = 0
        for _ in range(N_LAYERS):
            for w in range(n):
                qml.RY(p[idx], wires=w); idx += 1
            for a, b in pairs:
                qml.CNOT(wires=[a, b])
        for w in range(n):
            qml.RY(p[idx], wires=w); idx += 1
        return qml.expval(H)

    g = qml.grad(cost)
    res = minimize(lambda x: float(cost(pnp.array(x, requires_grad=False))), initial_point(n, seed),
                   jac=lambda x: np.array(g(pnp.array(x, requires_grad=True)), dtype=float),
                   method="L-BFGS-B", options={"maxiter": 150})
    E0 = exact_energy(model, n, param, delta)
    return dict(model=model, param=param, delta="" if delta is None else delta, n=n, start=start, ladder=ladder,
                seed=seed, rel_error_pct=100 * abs(float(res.fun) - E0) / abs(E0), n_iter=int(res.nit))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    tasks = [(m, p, d, n, s, lad, sd) for (m, p, d) in PROBS for lad in ("forward", "reverse")
             for s in ("zero", "plus") for sd in range(5)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run, tasks))
    with open(OUT.format(n=n), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    for (m, p, dl), g in d.groupby(["model", "param", "delta"], sort=False):
        for lad in ("forward", "reverse"):
            z = g[(g.ladder == lad) & (g.start == "zero")].sort_values("seed").rel_error_pct.values
            pl = g[(g.ladder == lad) & (g.start == "plus")].sort_values("seed").rel_error_pct.values
            print(f"{m} p={p} d={dl} n={n} {lad:7s}: median |0> {np.median(z):.4g}%  |+> {np.median(pl):.4g}%  "
                  f"|0>/|+> = {np.median(z) / np.median(pl):.3g}  |+> wins {(pl < z).sum()}/5")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
