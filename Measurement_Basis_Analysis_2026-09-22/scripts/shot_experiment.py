# -*- coding: utf-8 -*-
"""Part C: does the measurement grouping actually help the VQE optimizer?

Fixed total shot budget per energy evaluation. Three readout strategies:
  naive    - every Pauli term measured in its own setting
  qwc      - qubit-wise-commuting groups (2-3 settings)
  adapted  - Hamiltonian-matched basis rotation (FSFT) then ONE all-Z setting;
             only defined for the free-fermion models it exactly diagonalises
Everything else is held fixed: same ansatz, optimizer, seeds, budget and the
repo's protocol of re-scoring the final parameters exactly.
"""
from __future__ import annotations
import sys, json, time
import numpy as np
sys.path.insert(0, "/tmp/qftmb/repo"); sys.path.insert(0, "/tmp/qftmb/work")
import pennylane as qml
from scipy.optimize import minimize
import pauli as P, sine as S
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS
from qft_vqe.ansatze import count_params, apply_ansatz

HP = {"TightBinding": {"t": 1.0}, "HeisenbergXXX": {"J": 1.0}, "XYModel": {"J": 1.0},
      "XXZModel": {"Jxy": 1.0, "Jz": 0.5}, "TransverseIsing_h3": {"J": 1.0, "h": 3.0}}
FREE_FERMION = {"TightBinding", "XYModel"}      # FSFT diagonalises these exactly
N_QUBITS, REPS, ANSATZ, MAX_ITER, TOTAL_SHOTS = 4, 2, "EfficientSU2_linear", 150, 1024
N_SEEDS = 20

_HAD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SDG = np.array([[1, 0], [0, -1j]], dtype=complex)


def state_fn(n, reps, ansatz):
    dev = qml.device("default.qubit", wires=n)
    @qml.qnode(dev)
    def f(params):
        apply_ansatz(params, n, reps, ansatz)
        return qml.state()
    return f


def rotate_for_basis(psi, basis):
    """Apply the single-qubit gates that map the group's basis onto Z."""
    n = len(basis)
    v = psi.reshape([2] * n)
    for q, b in enumerate(basis):
        if b == "X":
            G = _HAD
        elif b == "Y":
            G = _HAD @ _SDG
        else:
            continue
        v = np.tensordot(G, v, axes=([1], [q])); v = np.moveaxis(v, 0, q)
    return v.reshape(-1)


def sample_group(psi, basis, strings, coeffs, idxs, shots, rng, n):
    """Sample one measurement setting; return its contribution to the energy."""
    pr = np.abs(rotate_for_basis(psi, basis)) ** 2
    pr = np.clip(pr, 0, None); pr /= pr.sum()
    draws = rng.choice(len(pr), size=shots, p=pr)
    bits = ((draws[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)
    total = 0.0
    for i in idxs:
        s = strings[i]
        act = [q for q, ch in enumerate(s) if ch != "I"]
        if not act:
            total += coeffs[i]; continue
        par = bits[:, act].sum(axis=1) % 2
        total += coeffs[i] * float(np.mean(1 - 2 * par))
    return total


def make_estimator(strategy, terms, n, rng, F=None):
    """Return (energy_estimator(psi), n_settings)."""
    strings = [s for s, _ in terms]; coeffs = [c for _, c in terms]
    if strategy == "naive":
        groups = [[i] for i in range(len(strings))]
    elif strategy == "qwc":
        groups = P.group_terms(strings, P.qubit_wise_commute)
    elif strategy == "adapted":
        groups = P.group_terms(strings, P.qubit_wise_commute)  # rebuilt below
    bases = [P.group_basis(strings, g) for g in groups]
    per = max(TOTAL_SHOTS // len(groups), 1)

    def est(psi):
        if F is not None:
            psi = F.conj().T @ psi
        return sum(sample_group(psi, bases[k], strings, coeffs, groups[k], per, rng, n)
                   for k in range(len(groups)))
    return est, len(groups), per


def run_one(model, strategy, seed, rng_seed):
    terms = HAMILTONIAN_BUILDERS[model](N_QUBITS, **HP[model])
    H = P.dense_from_terms(terms, N_QUBITS)
    E0 = float(np.linalg.eigvalsh(H)[0])
    F = None
    if strategy == "adapted":
        F = S.gaussian_matrix(S.dst_matrix(N_QUBITS).astype(complex), N_QUBITS)
        dec, _ = P.pauli_decompose(F.conj().T @ H @ F, tol=1e-9)
        terms = [(s, float(np.real(c))) for s, c in dec]
    rng = np.random.default_rng(rng_seed)
    est, n_set, per = make_estimator(strategy, terms, N_QUBITS, rng, F=F)
    sf = state_fn(N_QUBITS, REPS, ANSATZ)
    npar = count_params(ANSATZ, N_QUBITS, REPS)
    x0 = np.random.default_rng(seed).uniform(-np.pi, np.pi, npar)
    nfev = [0]
    def cost(x):
        nfev[0] += 1
        return est(np.asarray(sf(x), dtype=complex))
    res = minimize(cost, x0, method="COBYLA", options={"maxiter": MAX_ITER})
    psi = np.asarray(sf(res.x), dtype=complex)                 # exact re-scoring
    E_exact = float(np.real(np.vdot(psi, H @ psi)))
    return dict(model=model, strategy=strategy, seed=seed, n_settings=n_set,
                shots_per_setting=per, total_shots=TOTAL_SHOTS, nfev=nfev[0],
                E_vqe=E_exact, E0=E0, rel_error_pct=abs(E_exact - E0) / abs(E0) * 100)


if __name__ == "__main__":
    rows = []; t0 = time.time()
    for model in HP:
        strategies = ["naive", "qwc"] + (["adapted"] if model in FREE_FERMION else [])
        for strat in strategies:
            for seed in range(N_SEEDS):
                r = run_one(model, strat, seed, 10_000 + seed)
                rows.append(r)
                print(f"{model:20s} {strat:8s} seed={seed} settings={r['n_settings']:3d} "
                      f"shots/setting={r['shots_per_setting']:4d} nfev={r['nfev']:4d} "
                      f"rel_err={r['rel_error_pct']:8.3f}%", flush=True)
        print(flush=True)
    json.dump(rows, open("/tmp/qftmb/work/analysis_partC.json", "w"), indent=1)
    print(f"wrote analysis_partC.json  ({time.time()-t0:.0f}s)", flush=True)
