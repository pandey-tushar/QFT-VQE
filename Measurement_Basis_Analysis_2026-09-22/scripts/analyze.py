# -*- coding: utf-8 -*-
"""Measurement-basis analysis of the QFT-VQE Hamiltonians.

Part A: the bare Hamiltonians. How many distinct measurement settings does each
model need, and exactly which qubit must be rotated into which basis?
Part B: what happens to that cost when a transform is moved onto the observable.
"""
from __future__ import annotations
import sys, json, os, time
import numpy as np
sys.path.insert(0, "/tmp/qftmb/repo"); sys.path.insert(0, "/tmp/qftmb/work")
import pauli as P, transforms as T
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS, exact_ground_state_energy

MODELS = ["TightBinding", "HeisenbergXXX", "XYModel", "XXZModel", "TransverseIsing_h3"]
HPARAMS = {"TightBinding": {"t": 1.0}, "HeisenbergXXX": {"J": 1.0}, "XYModel": {"J": 1.0},
           "XXZModel": {"Jxy": 1.0, "Jz": 0.5}, "TransverseIsing_h3": {"J": 1.0, "h": 3.0}}


def ground_state_from_terms(terms, n):
    """Ground state via sparse eigsh (dense eigh for very small n)."""
    if n <= 8:
        H = P.dense_from_terms(terms, n)
        w, v = np.linalg.eigh(H)
        return float(w[0]), v[:, 0]
    import scipy.sparse.linalg as sla
    H = P.sparse_hamiltonian(terms, n)
    w, v = sla.eigsh(H, k=1, which="SA")
    return float(w[0]), np.asarray(v[:, 0]).ravel()


def shot_cost(groups, strings, coeffs, psi, n, eps=1e-3):
    """Shots for energy precision eps under variance-optimal allocation.

    N = (sum_g sqrt(Var_g))^2 / eps^2,  Var_g = <O_g^2> - <O_g>^2 in state psi.
    Uses direct statevector application: O(n 2^n) per term, no dense matrices.
    """
    tot = 0.0; per = []
    for g in groups:
        Opsi = np.zeros_like(psi, dtype=complex)
        for i in g:
            Opsi += coeffs[i] * P.apply_pauli_string(strings[i], psi)
        ev = float(np.real(np.vdot(psi, Opsi)))
        ev2 = float(np.real(np.vdot(Opsi, Opsi)))
        var = max(ev2 - ev ** 2, 0.0)
        per.append(var); tot += np.sqrt(var)
    return (tot ** 2) / (eps ** 2), per


def analyse_bare(model, n):
    terms = HAMILTONIAN_BUILDERS[model](n, **HPARAMS[model])
    strings = [s for s, _ in terms]; coeffs = [c for _, c in terms]
    E0, psi = ground_state_from_terms(terms, n)
    E0_repo = exact_ground_state_energy(terms, n)
    qwc = P.group_terms(strings, P.qubit_wise_commute)
    gc = P.group_terms(strings, P.commute)
    naive = [[i] for i in range(len(strings))]
    bases = [P.group_basis(strings, g) for g in qwc]
    n_naive, _ = shot_cost(naive, strings, coeffs, psi, n)
    n_qwc, _ = shot_cost(qwc, strings, coeffs, psi, n)
    n_gc_settings = len(gc)
    rot_qubits = [sum(1 for ch in b if ch in "XY") for b in bases]
    return dict(model=model, n=n, n_terms=len(strings), n_qwc=len(qwc), n_gc=n_gc_settings,
                bases=bases, rotated_qubits_per_group=rot_qubits,
                total_rotation_gates=int(sum(rot_qubits)),
                E0=E0, E0_repo=float(E0_repo), E0_err=abs(E0 - float(E0_repo)),
                shots_naive=n_naive, shots_qwc=n_qwc,
                shot_saving=n_naive / n_qwc if n_qwc > 0 else float("nan"),
                coeff_l1=float(sum(abs(c) for c in coeffs)))


def analyse_rotated(model, n, tname, arm, do_groups=True, tol=1e-9):
    terms = HAMILTONIAN_BUILDERS[model](n, **HPARAMS[model])
    H = P.dense_from_terms(terms, n)
    F = T.transform_matrix(tname, n)
    Hr = T.rotated_hamiltonian(H, F, arm)
    dec, imag = P.pauli_decompose(Hr, tol=tol)
    strings = [s for s, _ in dec]; coeffs = [complex(c).real for _, c in dec]
    out = dict(model=model, n=n, transform=tname, arm=arm,
               n_terms=len(strings), imag_residual=imag,
               coeff_l1=float(sum(abs(c) for c in coeffs)),
               hermiticity_err=float(np.abs(Hr - Hr.conj().T).max()))
    if do_groups and len(strings) <= 5000:
        t0 = time.time()
        qwc = P.group_terms(strings, P.qubit_wise_commute)
        out["n_qwc"] = len(qwc)
        out["group_seconds"] = round(time.time() - t0, 2)
        E0, psi = ground_state_from_terms(terms, n)
        psir = F @ psi if arm in ("Only-After", "Sandwich") else (F.conj().T @ psi if arm == "HRotated" else psi)
        out["n_diagonal_only"] = int(all(set(s) <= set("IZ") for s in strings))
        bases = [P.group_basis(strings, g) for g in qwc]
        out["max_rotated_qubits"] = int(max((sum(1 for ch in b if ch in "XY") for b in bases), default=0))
    else:
        out["n_qwc"] = None
    return out


if __name__ == "__main__":
    OUT = {}
    print("=" * 78); print("PART A - bare Hamiltonians, measurement settings")
    print("=" * 78)
    rows = []
    import sys as _s
    for m in MODELS:
        for n in (4, 6, 8, 10, 12):
            r = analyse_bare(m, n); rows.append(r)
            print(f"{m:20s} n={n:2d}  terms={r['n_terms']:3d}  QWC groups={r['n_qwc']}  "
                  f"GC groups={r['n_gc']}  E0 err vs repo={r['E0_err']:.2e}  "
                  f"shots naive/QWC = {r['shots_naive']:.3g}/{r['shots_qwc']:.3g} "
                  f"(x{r['shot_saving']:.2f})", flush=True)
    OUT["bare"] = rows
    json.dump(OUT, open("/tmp/qftmb/work/analysis_partA.json", "w"), indent=1, default=str)
    print("\nwrote analysis_partA.json")
