# -*- coding: utf-8 -*-
"""Tables for the commutation-structure analysis (C1, C2, C3)."""
from __future__ import annotations
import json, os, numpy as np
W = "/tmp/qftmb/work"
B = "/tmp/qftmb/repo/Measurement_Basis_Analysis_2026-09-22"
T = f"{B}/tex/tables"; os.makedirs(T, exist_ok=True)
SHORT = {"TightBinding": "TightBinding", "XYModel": "XY", "HeisenbergXXX": "Heisenberg",
         "XXZModel": "XXZ", "TransverseIsing_h3": r"TFIM ($h{=}3$)"}
MODELS = ["TightBinding", "XYModel", "HeisenbergXXX", "XXZModel", "TransverseIsing_h3"]
def emit(name, colspec, head, body, cap, short, label, size=r"\small"):
    open(f"{T}/{name}.tex", "w").write("\n".join([
        r"\begin{table}[htbp]\centering" + size,
        r"\caption[%s]{%s}\label{%s}" % (short, cap, label),
        r"\begin{tabular}{%s}" % colspec, r"\toprule", head + r" \\", r"\midrule",
        body.rstrip(), r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n")
    print("  ", name)

# ---- C1: commutation structure of the bare Hamiltonians ----
CJ = json.load(open(f"{W}/commutation.json"))
rows = []
for m in MODELS:
    d = CJ[m]["8"]
    rows.append(" & ".join([SHORT[m], str(d["n_terms"]), str(d["n_pairs"]),
        f"{d['n_commuting']} ({d['frac_commuting']*100:.0f}\\%)", str(d["n_anticommuting"]),
        f"{d['n_qwc']} ({d['frac_qwc']*100:.0f}\\%)", str(d["n_commuting_not_qwc"]),
        str(d["settings_qwc"]), str(d["settings_gc"])]) + r" \\")
emit("C1_commstruct", "@{}lrrrrrrcc@{}",
     r"\textbf{Model} & \textbf{Terms} & \textbf{Pairs} & \textbf{Comm.} & \textbf{Anti.} & "
     r"\textbf{QWC} & \textbf{C.$\neq$QWC} & \textbf{Set.} & \textbf{w/ ent.}",
     "\n".join(rows),
     r"\textbf{Table 6 --- commutation structure of the bare Hamiltonians} ($n=8$). Every pair of "
     r"Pauli strings either commutes or anticommutes; there is no third case. ``Commute'' counts "
     r"pairs sharing \emph{some} eigenbasis; ``Qubit-wise'' counts the subset measurable with "
     r"single-qubit rotations alone. ``C.\ not QWC'' is the gap between them --- pairs that could "
     r"share a setting only via an entangling readout. \texttt{TFIM} has \emph{zero} such pairs, "
     r"which is why an entangling readout cannot help it.",
     "Table 6 --- commutation structure of the bare Hamiltonians", "tab:commstruct",
     size=r"\footnotesize")

# ---- C2: per-qubit conflict location ----
rows = []
for m in MODELS:
    d = CJ[m]["8"]
    c = d["per_qubit_conflicts"]; a = d["per_qubit_anticommuting"]
    rows.append(" & ".join([SHORT[m], " ".join(f"{x}" for x in c), " ".join(f"{x}" for x in a),
        f"{max(c)/min(c):.0f}$\\times$" if min(c) else "---"]) + r" \\")
emit("C2_conflictloc", "@{}lccc@{}",
     r"\textbf{Model} & \textbf{Conflicts per qubit ($q_1\ldots q_8$)} & "
     r"\textbf{of which anticommuting} & \textbf{interior/edge}",
     "\n".join(rows),
     r"\textbf{Table 7 --- where the basis conflicts sit} ($n=8$). A conflict is a term pair that "
     r"demands different non-identity bases on that qubit. Conflicts concentrate on the interior of "
     r"the chain, because an interior site belongs to two bonds while an edge site belongs to one. "
     r"For \texttt{TFIM} every conflict is anticommuting; for the others only half are.",
     "Table 7 --- location of basis conflicts", "tab:conflictloc", size=r"\footnotesize")

# ---- C3: commutation structure after each transform ----
CT = json.load(open(f"{W}/commutation_transforms.json"))
order = ["None", "Hadamard-layer", "FSFT (DST)", "FFFT (DFT)", "AQFT2", "AQFT3", "QFT", "FracQFT-a05"]
rows = []
for t in order:
    cells = []
    for m in ["TightBinding", "HeisenbergXXX", "TransverseIsing_h3"]:
        r = next(x for x in CT if x["model"] == m and x["transform"] == t)
        bold = r["settings_qwc"] == 1
        v = f"{r['n_terms']} / {r['frac_commuting']*100:.0f}\\% / {r['settings_qwc']}"
        cells.append((r"\textbf{%s}" % v) if bold else v)
    rows.append(" & ".join([t.replace("_", r"\_")] + cells) + r" \\")
emit("C3_commtransform", "@{}lccc@{}",
     r"\textbf{Transform} & \textbf{TightBinding} & \textbf{Heisenberg} & \textbf{TFIM}",
     "\n".join(rows),
     r"\textbf{Table 8 --- commutation structure after each transform} ($n=4$), reported as "
     r"\emph{terms / \% commuting / settings}. Two uniformly random Pauli strings commute with "
     r"probability exactly $1/2$, so a commuting fraction near 50\% means the operator retains "
     r"\emph{no} usable structure. Every Fourier-type transform lands there. The Hadamard layer "
     r"leaves the structure untouched; the sine transform makes it perfect for the two free-fermion "
     r"models.",
     "Table 8 --- commutation structure after each transform", "tab:commtransform")
print("commutation tables written")
