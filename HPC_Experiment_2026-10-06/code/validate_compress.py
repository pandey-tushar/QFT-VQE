"""Validate mps_compress.py (canonical-form compression + adjoint gradients).

1. exact simulator vs the Stage-2 simulator (L=2) and vs PennyLane lightning (L=4, 6)
2. compression with chi >= 2^L reproduces the exact energy
3. truncation: energy error and infidelity vs chi; infidelity ~ discarded weight; variational
4. adjoint gradient: equals autodiff without truncation; error vs the true circuit gradient
   for chi = 8, 16, 32 (backward cap 2 chi), at VQE-like and random angles
Writes ../results/validation_compress.json.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, pauli_terms, exact_energy
from mps_vqe import MPSAnsatzEnergy
from mps_compress import CompressedAnsatz, n_params

rng = np.random.default_rng(7)


def overlap(a, b):
    E = np.ones((1, 1))
    for x, y in zip(a, b):
        E = np.tensordot(np.tensordot(E, np.asarray(x), axes=(0, 0)), np.asarray(y), axes=([0, 1], [0, 1]))
    return float(E[0, 0])


def lightning_check():
    import pennylane as qml
    from pennylane import numpy as pnp
    P = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    dE = dG = 0.0
    for (m, p, dl) in [PROBLEMS[1], PROBLEMS[6], PROBLEMS[9]]:
        for L in (4, 6):
            for had in (False, True):
                n = 10
                c, o = [], []
                for cf, fs in pauli_terms(m, n, p, dl):
                    op = P[fs[0][0]](fs[0][1])
                    for q, w in fs[1:]:
                        op = op @ P[q](w)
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
                th = rng.uniform(-np.pi, np.pi, n_params(n, L))
                e_ref = float(f(pnp.array(th, requires_grad=False)))
                g_ref = np.array(qml.grad(f)(pnp.array(th, requires_grad=True)), dtype=float)
                e, g = CompressedAnsatz(m, n, p, dl, L, had).value_and_grad(th)
                ea, ga = CompressedAnsatz(m, n, p, dl, L, had).value_and_grad_adjoint(th)
                dE = max(dE, abs(e - e_ref), abs(ea - e_ref))
                dG = max(dG, float(np.abs(g - g_ref).max()), float(np.abs(ga - g_ref).max()))
    return {"max_energy_diff": dE, "max_grad_diff": dG}


def main():
    out = {}
    d1 = 0.0
    for (m, p, dl) in PROBLEMS:
        th = rng.uniform(-np.pi, np.pi, n_params(12, 2))
        e1, g1 = MPSAnsatzEnergy(m, 12, p, dl, True).value_and_grad(th)
        e2, g2 = CompressedAnsatz(m, 12, p, dl, 2, True).value_and_grad_adjoint(th)
        d1 = max(d1, abs(e1 - e2), float(np.abs(g1 - g2).max()))
    out["exact_L2_vs_stage2_max_diff"] = d1
    try:
        out["exact_L46_vs_statevector"] = lightning_check()
    except ImportError:
        out["exact_L46_vs_statevector"] = "pennylane not installed"
    rows = []
    n, L = 24, 6
    for (m, p, dl) in [PROBLEMS[1], PROBLEMS[9]]:
        E0 = exact_energy(m, n, p, dl)
        for scale in (0.1, 1.0):
            th = rng.uniform(-np.pi, np.pi, n_params(n, L)) * scale
            ex = CompressedAnsatz(m, n, p, dl, L, True)
            e_ex = float(ex.energy(th)); s_ex = [np.asarray(t) for t in ex.state(th)]
            for method, chi in [("svd", 64), ("svd", 4), ("svd", 8), ("svd", 16), ("svd", 32),
                                ("fit", 8), ("fit", 16)]:
                sim = CompressedAnsatz(m, n, p, dl, L, True, method=method, chi=chi)
                e = float(sim.energy(th)); st = sim.state(th)
                fid = overlap(st, s_ex) ** 2 / (overlap(st, st) * overlap(s_ex, s_ex))
                rows.append(dict(problem=f"{m} p={p} d={dl}", scale=scale, method=method, chi=chi,
                                 energy_err_vs_exact=abs(e - e_ex) / abs(e_ex),
                                 below_E0=bool(e < E0 - 1e-9), infidelity=max(0.0, 1 - fid),
                                 discarded_weight=sim.stats["discarded_weight"]))
    out["truncation"] = rows
    g = []
    m, p, dl = PROBLEMS[1]
    for scale in (0.1, 1.0):
        th = rng.uniform(-np.pi, np.pi, n_params(16, 6)) * scale
        e_ex, g_ex = CompressedAnsatz(m, 16, p, dl, 6, True).value_and_grad(th)
        ea, ga = CompressedAnsatz(m, 16, p, dl, 6, True).value_and_grad_adjoint(th)
        g.append(dict(chi="exact", scale=scale, rel_grad_err=float(np.linalg.norm(ga - g_ex) / np.linalg.norm(g_ex))))
        for chi in (8, 16, 32):
            ea, ga = CompressedAnsatz(m, 16, p, dl, 6, True, method="svd", chi=chi).value_and_grad_adjoint(th, chi_back=2 * chi)
            g.append(dict(chi=chi, scale=scale, energy_rel_err=abs(ea - e_ex) / abs(e_ex),
                          rel_grad_err=float(np.linalg.norm(ga - g_ex) / np.linalg.norm(g_ex))))
    out["adjoint_gradient"] = g
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "validation_compress.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "truncation"}, indent=1))
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2e}"))


if __name__ == "__main__":
    main()
