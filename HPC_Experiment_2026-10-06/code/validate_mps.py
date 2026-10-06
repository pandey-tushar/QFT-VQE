"""Validate the exact-MPS simulator against PennyLane lightning.qubit.

1. Energy and gradient at random angles, every problem, both starts, n = 6, 10, 14.
2. Energy at n = 100 is variational: never below the exact free-fermion energy.
Writes ../results/validation_mps.json.
"""
import json, os, sys, time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, N_LAYERS, pauli_terms, exact_energy, n_params
from mps_vqe import MPSAnsatzEnergy

P = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}


def lightning_cost(model, n, param, delta, hadamard):
    coeffs, ops = [], []
    for c, fs in pauli_terms(model, n, param, delta):
        op = P[fs[0][0]](fs[0][1])
        for p, w in fs[1:]:
            op = op @ P[p](w)
        coeffs.append(c); ops.append(op)
    H = qml.Hamiltonian(coeffs, ops)
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev, diff_method="adjoint")
    def cost(p):
        if hadamard:
            for w in range(n):
                qml.Hadamard(wires=w)
        idx = 0
        for _ in range(N_LAYERS):
            for w in range(n):
                qml.RY(p[idx], wires=w); idx += 1
            for i in range(n - 1):
                qml.CNOT(wires=[i, i + 1])
        for w in range(n):
            qml.RY(p[idx], wires=w); idx += 1
        return qml.expval(H)
    return cost


def main():
    rng = np.random.default_rng(2026)
    out = {"energy_gradient": [], "variational_n100": []}
    worst_e = worst_g = 0.0
    for (model, param, delta) in PROBLEMS:
        for n in (6, 10, 14):
            for had in (False, True):
                th = rng.uniform(-np.pi, np.pi, n_params(n))
                c = lightning_cost(model, n, param, delta, had)
                e_ref = float(c(pnp.array(th, requires_grad=False)))
                g_ref = np.array(qml.grad(c)(pnp.array(th, requires_grad=True)), dtype=float)
                e, g = MPSAnsatzEnergy(model, n, param, delta, had).value_and_grad(th)
                de, dg = abs(e - e_ref), float(np.max(np.abs(g - g_ref)))
                worst_e, worst_g = max(worst_e, de), max(worst_g, dg)
                out["energy_gradient"].append(dict(model=model, param=param, delta=delta, n=n,
                                                   hadamard=had, dE=de, max_dgrad=dg))
    for (model, param, delta) in PROBLEMS:
        sim = MPSAnsatzEnergy(model, 100, param, delta, True)
        E0 = exact_energy(model, 100, param, delta)
        lows = min(float(sim.energy(rng.uniform(-np.pi, np.pi, n_params(100))))
                   for _ in range(20))
        out["variational_n100"].append(dict(model=model, param=param, delta=delta,
                                            lowest_random=lows, exact=E0, ok=lows >= E0 - 1e-9))
    t = time.time(); MPSAnsatzEnergy("TFIM", 100, 3.0, None, True).value_and_grad(
        rng.uniform(-np.pi, np.pi, n_params(100)))
    out["summary"] = dict(max_energy_diff=worst_e, max_gradient_diff=worst_g,
                          checks=len(out["energy_gradient"]),
                          variational_ok=all(r["ok"] for r in out["variational_n100"]),
                          seconds_per_energy_and_gradient_n100=time.time() - t)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                        "validation_mps.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
