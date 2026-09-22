# -*- coding: utf-8 -*-
"""Commutation structure of the rotated observable F^dag H F, for every transform."""
from __future__ import annotations
import sys, json
import numpy as np
sys.path.insert(0, "/tmp/qftmb/repo"); sys.path.insert(0, "/tmp/qftmb/work")
import pauli as P, transforms as T, sine as S, commutation as CM
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS

MODELS = CM.MODELS; HP = CM.HP
def fmat(name, n):
    if name == "None":       return np.eye(2 ** n, dtype=complex)
    if name == "FSFT (DST)": return S.gaussian_matrix(S.dst_matrix(n).astype(complex), n)
    if name == "FFFT (DFT)": return S.gaussian_matrix(S.dft_matrix(n), n)
    return T.transform_matrix(name, n)
TRANSFORMS = ["None", "QFT", "AQFT2", "AQFT3", "FracQFT-a05", "FFFT (DFT)", "FSFT (DST)", "Hadamard-layer"]

if __name__ == "__main__":
    rows = []
    n = 4
    print(f"Commutation structure of F^dag H F   (n={n})\n")
    print(f"{'model':20s} {'transform':15s} {'terms':>6} {'pairs':>7} {'comm%':>7} "
          f"{'QWC%':>7} {'c-not-QWC':>10} {'QWC set':>8} {'GC set':>7}")
    for m in MODELS:
        for t in TRANSFORMS:
            terms = HAMILTONIAN_BUILDERS[m](n, **HP[m])
            H = P.dense_from_terms(terms, n); F = fmat(t, n)
            dec, _ = P.pauli_decompose(F.conj().T @ H @ F, tol=1e-9)
            ss = [s for s, _ in dec]
            st, _, _ = CM.analyse(ss)
            gq = P.group_terms(ss, P.qubit_wise_commute)
            gc = P.group_terms(ss, P.commute)
            r = dict(model=m, transform=t, n=n, **{k: v for k, v in st.items() if k != "terms"},
                     settings_qwc=len(gq), settings_gc=len(gc))
            rows.append(r)
            print(f"{m:20s} {t:15s} {st['n_terms']:>6} {st['n_pairs']:>7} "
                  f"{st['frac_commuting']:>6.1%} {st['frac_qwc']:>6.1%} "
                  f"{st['n_commuting_not_qwc']:>10} {len(gq):>8} {len(gc):>7}", flush=True)
        print(flush=True)
    json.dump(rows, open("/tmp/qftmb/work/commutation_transforms.json", "w"), indent=1)
    print("wrote commutation_transforms.json")
