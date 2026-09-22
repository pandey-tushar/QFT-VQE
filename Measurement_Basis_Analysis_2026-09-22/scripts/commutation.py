# -*- coding: utf-8 -*-
"""The commutation structure BEHIND the measurement settings.

For every pair of Pauli terms in each Hamiltonian this records:
  * do they COMMUTE or ANTICOMMUTE?            (can they share an eigenbasis at all)
  * do they QUBIT-WISE commute?                (can single-qubit rotations suffice)
  * if not, WHICH QUBIT is responsible?        (the basis conflict, located)
Two Pauli strings always either commute or anticommute - there is no third case -
so the full structure is a binary matrix, reported here exactly.
"""
from __future__ import annotations
import sys, json, itertools
import numpy as np
sys.path.insert(0, "/tmp/qftmb/repo"); sys.path.insert(0, "/tmp/qftmb/work")
import pauli as P
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS

MODELS = ["TightBinding", "XYModel", "HeisenbergXXX", "XXZModel", "TransverseIsing_h3"]
HP = {"TightBinding": {"t": 1.0}, "XYModel": {"J": 1.0}, "HeisenbergXXX": {"J": 1.0},
      "XXZModel": {"Jxy": 1.0, "Jz": 0.5}, "TransverseIsing_h3": {"J": 1.0, "h": 3.0}}


def conflict_qubits(a: str, b: str) -> list[int]:
    """Qubits where a and b demand DIFFERENT non-identity bases (a QWC conflict)."""
    return [q for q, (x, y) in enumerate(zip(a, b)) if x != "I" and y != "I" and x != y]


def analyse(strings):
    n = len(strings[0]); m = len(strings)
    comm = np.zeros((m, m), dtype=bool)
    qwc = np.zeros((m, m), dtype=bool)
    per_qubit_conflicts = np.zeros(n, dtype=int)
    per_qubit_anti = np.zeros(n, dtype=int)
    pairs = 0; n_comm = 0; n_anti = 0; n_qwc = 0; n_comm_not_qwc = 0
    for i, j in itertools.combinations(range(m), 2):
        a, b = strings[i], strings[j]
        cq = conflict_qubits(a, b)
        c = (len(cq) % 2 == 0)            # commute iff an EVEN number of anticommuting positions
        q = (len(cq) == 0)                # qubit-wise commute iff NO conflicting position
        comm[i, j] = comm[j, i] = c
        qwc[i, j] = qwc[j, i] = q
        pairs += 1; n_comm += c; n_anti += (not c); n_qwc += q
        n_comm_not_qwc += (c and not q)
        for qq in cq:
            per_qubit_conflicts[qq] += 1
            if not c:
                per_qubit_anti[qq] += 1
    np.fill_diagonal(comm, True); np.fill_diagonal(qwc, True)
    return dict(n_terms=m, n_qubits=n, n_pairs=pairs,
                n_commuting=int(n_comm), n_anticommuting=int(n_anti),
                n_qwc=int(n_qwc), n_commuting_not_qwc=int(n_comm_not_qwc),
                frac_commuting=n_comm / pairs if pairs else 1.0,
                frac_qwc=n_qwc / pairs if pairs else 1.0,
                per_qubit_conflicts=per_qubit_conflicts.tolist(),
                per_qubit_anticommuting=per_qubit_anti.tolist()), comm, qwc


if __name__ == "__main__":
    out = {}
    for m in MODELS:
        out[m] = {}
        for n in (4, 6, 8):
            terms = HAMILTONIAN_BUILDERS[m](n, **HP[m])
            strings = [s for s, _ in terms]
            st, comm, qwc = analyse(strings)
            gq = P.group_terms(strings, P.qubit_wise_commute)
            gc = P.group_terms(strings, P.commute)
            st["settings_qwc"] = len(gq); st["settings_gc"] = len(gc)
            st["bases"] = [P.group_basis(strings, g) for g in gq]
            st["terms"] = strings
            if n == 4:
                st["commute_matrix"] = comm.astype(int).tolist()
                st["qwc_matrix"] = qwc.astype(int).tolist()
            out[m][n] = st
            print(f"{m:20s} n={n}: {st['n_terms']:2d} terms, {st['n_pairs']:4d} pairs | "
                  f"commute {st['n_commuting']:4d} ({st['frac_commuting']:5.1%})  "
                  f"anticommute {st['n_anticommuting']:4d} | "
                  f"qubit-wise {st['n_qwc']:4d} ({st['frac_qwc']:5.1%}) | "
                  f"commute-but-not-QWC {st['n_commuting_not_qwc']:4d} | "
                  f"settings QWC={st['settings_qwc']} GC={st['settings_gc']}", flush=True)
        print(flush=True)
    json.dump(out, open("/tmp/qftmb/work/commutation.json", "w"), indent=1)
    print("wrote commutation.json")
