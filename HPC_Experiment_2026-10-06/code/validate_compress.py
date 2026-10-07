"""Validate mps_compress.py. Writes ../results/validation_compress.json."""
import json, os, sys, time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, pauli_terms, exact_energy
from mps_vqe import MPSAnsatzEnergy
from mps_compress import CompressedAnsatz, n_params

P = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
rng = np.random.default_rng(7)


def lightning(model, n, param, delta, L, had):
    c, o = [], []
    for cf, fs in pauli_terms(model, n, param, delta):
        op = P[fs[0][0]](fs[0][1])
        for p, w in fs[1:]:
            op = op @ P[p](w)
        c.append(cf); o.append(op)
    H = qml.Hamiltonian(c, o)

    @qml.qnode(qml.device("lightning.qubit", wires=n), diff_method="adjoint")
    def f(t):
        if had:
            for w in range(n):
                qml.Hadamard(wires=w)
        i = 0
        for layer in range(L + 1):
            for w in range(n):
                qml.RY(t[i], wires=w); i += 1
            if layer < L:
                for w in range(n - 1):
                    qml.CNOT(wires=[w, w + 1])
        return qml.expval(H)
    return f


def overlap(a, b):
    E = np.ones((1, 1))
    for x, y in zip(a, b):
        E = np.einsum("ab,asr,bsq->rq", E, np.asarray(x), np.asarray(y), optimize=True)
    return float(E[0, 0])


def fidelity(a, b):
    return overlap(a, b) ** 2 / (overlap(a, a) * overlap(b, b))


def main():
    out = {}
    # 1. exact L=2 vs the Stage-2 simulator
    d1 = 0.0
    for (m, p, dl) in PROBLEMS:
        th = rng.uniform(-np.pi, np.pi, n_params(12, 2))
        e1, g1 = MPSAnsatzEnergy(m, 12, p, dl, True).value_and_grad(th)
        e2, g2 = CompressedAnsatz(m, 12, p, dl, 2, True).value_and_grad(th)
        d1 = max(d1, abs(e1 - e2), float(np.abs(g1 - g2).max()))
    out["exact_L2_vs_stage2_max_diff"] = d1
    # 2. exact L=4,6 vs statevector (energy and gradient)
    dE = dG = 0.0
    for (m, p, dl) in [PROBLEMS[1], PROBLEMS[6], PROBLEMS[9]]:
        for L in (4, 6):
            for had in (False, True):
                th = rng.uniform(-np.pi, np.pi, n_params(10, L))
                f = lightning(m, 10, p, dl, L, had)
                e_ref = float(f(pnp.array(th, requires_grad=False)))
                g_ref = np.array(qml.grad(f)(pnp.array(th, requires_grad=True)), dtype=float)
                e, g = CompressedAnsatz(m, 10, p, dl, L, had).value_and_grad(th)
                dE, dG = max(dE, abs(e - e_ref)), max(dG, float(np.abs(g - g_ref).max()))
    out["exact_L46_vs_statevector"] = {"max_energy_diff": dE, "max_grad_diff": dG}
    # 3-6. truncation behaviour at n=24, L=6 (exact bond dimension 64)
    n, L = 24, 6
    rows = []
    for (m, p, dl) in [PROBLEMS[1], PROBLEMS[9]]:
        E0 = exact_energy(m, n, p, dl)
        for scale in (0.1, 1.0):
            th = rng.uniform(-np.pi, np.pi, n_params(n, L)) * scale
            ex = CompressedAnsatz(m, n, p, dl, L, True)
            e_ex = float(ex.energy(th)); s_ex = ex.state(th)
            s_ex = [np.asarray(t) for t in s_ex]
            for method, chi in [("svd", 64), ("svd", 4), ("svd", 8), ("svd", 16), ("svd", 32),
                                ("fit", 4), ("fit", 8), ("fit", 16)]:
                sim = CompressedAnsatz(m, n, p, dl, L, True, method=method, chi=chi)
                e = float(sim.energy(th))
                st = [np.asarray(t) for t in sim.state(th)]
                rows.append(dict(problem=f"{m} p={p} d={dl}", scale=scale, method=method, chi=chi,
                                 energy_err_vs_exact=abs(e - e_ex) / abs(e_ex),
                                 below_E0=bool(e < E0 - 1e-9),
                                 infidelity=1 - fidelity(st, s_ex),
                                 discarded_weight=sim.stats["discarded_weight"]))
    out["truncation"] = rows
    # 6. frozen-projector gradient vs finite differences of the truncated energy
    grad_rows = []
    for chi in (8, 16, 32):
        for scale in (0.1, 1.0):
            m, p, dl = PROBLEMS[1]
            sim = CompressedAnsatz(m, 16, p, dl, 6, True, method="svd", chi=chi)
            th = rng.uniform(-np.pi, np.pi, n_params(16, 6)) * scale
            _, g = sim.value_and_grad(th)
            idx = rng.choice(len(th), 12, replace=False); h = 1e-5
            fd = np.array([(float(sim.energy(th + h * np.eye(len(th))[i])) -
                            float(sim.energy(th - h * np.eye(len(th))[i]))) / (2 * h) for i in idx])
            grad_rows.append(dict(chi=chi, scale=scale,
                                  rel_grad_err=float(np.linalg.norm(g[idx] - fd) / np.linalg.norm(fd)),
                                  discarded_weight=sim.stats["discarded_weight"]))
    out["frozen_gradient"] = grad_rows
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                        "validation_compress.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "truncation"}, indent=1))
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2e}"))


if __name__ == "__main__":
    main()
