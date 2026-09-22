# -*- coding: utf-8 -*-
"""Which transform diagonalises which boundary condition?

Builds the free-fermion hopping chain by explicit Jordan-Wigner (the same
construction the repo's own verify_ffft_vs_qft.py uses) so open and periodic
chains are both encoded correctly, then measures the off-diagonal weight left
by the DFT-based FFFT and the DST-based FSFT.
"""
from __future__ import annotations
import sys, json
import numpy as np
sys.path.insert(0, "/tmp/qftmb/repo"); sys.path.insert(0, "/tmp/qftmb/work")
import pauli as P, sine as S, jw
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS

rows = []
# cross-check that the repo's spin TightBinding IS the open fermionic chain
checks = []
for n in (4, 6, 8):
    spin = P.dense_from_terms(HAMILTONIAN_BUILDERS["TightBinding"](n, t=1.0), n)
    c = jw.jw_operators(n)
    ferm = jw.free_fermion_H(jw.hopping_matrix(n, periodic=False), c)
    checks.append(dict(n=n, max_abs_difference=float(np.abs(spin - ferm).max())))
    print(f"cross-check n={n}: max|spin_H - fermion_H| = {checks[-1]['max_abs_difference']:.2e}")

for n in (4, 6, 8):
    for per in (False, True):
        c = jw.jw_operators(n)
        H = jw.free_fermion_H(jw.hopping_matrix(n, periodic=per), c)
        for name, U in [("FFFT (DFT)", S.dft_matrix(n)),
                        ("FSFT (DST)", S.dst_matrix(n).astype(complex))]:
            F = S.gaussian_matrix(U, n)
            Hr = F.conj().T @ H @ F
            D = np.diag(np.diag(Hr))
            off = float(np.linalg.norm(Hr - D) / np.linalg.norm(Hr))
            dec, _ = P.pauli_decompose(Hr, tol=1e-9)
            ss = [s for s, _ in dec]
            g = P.group_terms(ss, P.qubit_wise_commute)
            rows.append(dict(n=n, boundary="periodic" if per else "open", transform=name,
                             offdiag=off, n_terms=len(ss), n_qwc=len(g),
                             all_Z=bool(all(set(s) <= set("IZ") for s in ss)),
                             diagonalised=bool(off < 1e-10)))
            print(f"n={n} {'periodic' if per else 'open':9s} {name:12s} "
                  f"offdiag={off:.2e} terms={len(ss):4d} settings={len(g):3d} "
                  f"diagonalised={rows[-1]['diagonalised']}", flush=True)
json.dump(rows, open("/tmp/qftmb/work/analysis_bc.json", "w"), indent=1)
json.dump(checks, open("/tmp/qftmb/work/crosscheck_jw.json", "w"), indent=1)
print("wrote analysis_bc.json")
