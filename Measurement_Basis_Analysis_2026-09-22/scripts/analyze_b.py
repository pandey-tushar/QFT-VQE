# -*- coding: utf-8 -*-
"""Part B: measurement cost of the ROTATED observable F H F^dag.

The benchmarked circuits keep the observable fixed at H and put the transform in
the state, so their measurement cost is always that of H. The equivalent
"rotate the observable" implementation costs no extra gates but must measure
F H F^dag instead. This quantifies that trade.
"""
from __future__ import annotations
import sys, json, time
import numpy as np
sys.path.insert(0, "/tmp/qftmb/repo"); sys.path.insert(0, "/tmp/qftmb/work")
import pauli as P, transforms as T
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS

MODELS = ["TightBinding", "HeisenbergXXX", "XYModel", "XXZModel", "TransverseIsing_h3"]
HPARAMS = {"TightBinding": {"t": 1.0}, "HeisenbergXXX": {"J": 1.0}, "XYModel": {"J": 1.0},
           "XXZModel": {"Jxy": 1.0, "Jz": 0.5}, "TransverseIsing_h3": {"J": 1.0, "h": 3.0}}
TRANSFORMS = ["QFT", "AQFT2", "AQFT3", "FracQFT-a05", "FFFT", "Hadamard-layer"]
TOL = 1e-9


def run(model, n, tname):
    terms = HAMILTONIAN_BUILDERS[model](n, **HPARAMS[model])
    H = P.dense_from_terms(terms, n)
    F = T.transform_matrix(tname, n)
    Hr = F @ H @ F.conj().T                      # the "Only-After / Sandwich" observable
    dec, imag = P.pauli_decompose(Hr, tol=TOL)
    strings = [s for s, _ in dec]
    coeffs = [float(np.real(c)) for _, c in dec]
    rec = P.dense_from_terms(list(zip(strings, coeffs)), n)
    rec_err = float(np.abs(Hr - rec).max())
    out = dict(model=model, n=n, transform=tname,
               n_terms_bare=len(terms), n_terms_rot=len(strings),
               term_blowup=len(strings) / len(terms),
               imag_residual=imag, reconstruction_err=rec_err,
               l1_bare=float(sum(abs(c) for _, c in terms)),
               l1_rot=float(sum(abs(c) for c in coeffs)),
               all_diagonal=bool(all(set(s) <= set("IZ") for s in strings)))
    if len(strings) <= 4200:
        t0 = time.time()
        qwc = P.group_terms(strings, P.qubit_wise_commute)
        out["n_qwc_rot"] = len(qwc)
        out["group_seconds"] = round(time.time() - t0, 1)
    else:
        out["n_qwc_rot"] = None
    return out


if __name__ == "__main__":
    rows = []
    for n in (4, 6):
        for m in MODELS:
            bare = len(HAMILTONIAN_BUILDERS[m](n, **HPARAMS[m]))
            for t in TRANSFORMS:
                r = run(m, n, t); rows.append(r)
                g = r["n_qwc_rot"]
                print(f"n={n:2d} {m:20s} {t:15s} terms {bare:3d} -> {r['n_terms_rot']:6d} "
                      f"(x{r['term_blowup']:7.1f})  QWC groups={g}  "
                      f"diagonal={r['all_diagonal']}  recon_err={r['reconstruction_err']:.1e}",
                      flush=True)
        print(flush=True)
    json.dump(rows, open("/tmp/qftmb/work/analysis_partB.json", "w"), indent=1, default=str)
    print("wrote analysis_partB.json", flush=True)
