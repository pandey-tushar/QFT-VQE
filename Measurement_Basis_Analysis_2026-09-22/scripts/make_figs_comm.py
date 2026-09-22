# -*- coding: utf-8 -*-
"""Figures for the commutation-structure analysis."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, json, sys, os
sys.path.insert(0, "/tmp/qftmb/work"); sys.path.insert(0, "/tmp/qftmb/repo")
import pauli as P, commutation as CM, sine as S, transforms as T
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS
OUT = "/tmp/qftmb/repo/Measurement_Basis_Analysis_2026-09-22/figures"
plt.rcParams.update({"font.size": 8, "figure.dpi": 160, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": .3, "grid.linewidth": .4})
def save(f, n): f.savefig(f"{OUT}/{n}.pdf"); f.savefig(f"{OUT}/{n}.png"); plt.close(f); print(" wrote", n)
SHORT = {"TightBinding": "TightBinding", "XYModel": "XY", "HeisenbergXXX": "Heisenberg",
         "XXZModel": "XXZ", "TransverseIsing_h3": "TFIM"}
MODELS = CM.MODELS

# ---- C1: the commutation matrices themselves ----
n = 4
fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.4))
cases = [("None", "no transform"), ("QFT", "after QFT"), ("FSFT (DST)", "after sine transform")]
for col, (tname, title) in enumerate(cases):
    terms = HAMILTONIAN_BUILDERS["TightBinding"](n, t=1.0)
    H = P.dense_from_terms(terms, n)
    F = (np.eye(2**n, dtype=complex) if tname == "None" else
         (S.gaussian_matrix(S.dst_matrix(n).astype(complex), n) if tname.startswith("FSFT")
          else T.transform_matrix(tname, n)))
    dec, _ = P.pauli_decompose(F.conj().T @ H @ F, tol=1e-9)
    ss = [s for s, _ in dec]
    st, comm, qwc = CM.analyse(ss)
    for row, (M, lab) in enumerate([(comm, "commute"), (qwc, "qubit-wise commute")]):
        ax = axes[row, col]
        ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
        npair = len(ss) * (len(ss) - 1) // 2
        ngood = int((M.sum() - len(ss)) // 2)
        ax.set_title(f"{title if row == 0 else ''}\n{lab}: {ngood} of {npair} pairs",
                     fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        if len(ss) <= 8:
            ax.set_yticks(range(len(ss))); ax.set_yticklabels(ss, fontsize=5.5)
            if row == 1:
                ax.set_xticks(range(len(ss))); ax.set_xticklabels(ss, rotation=90, fontsize=5.5)
fig.suptitle("Commutation structure of TightBinding ($n=4$): green = compatible, red = conflict",
             fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.subplots_adjust(hspace=0.45)
save(fig, "C1_commutation_matrices")

# ---- C2: commuting / QWC fraction vs transform ----
CT = json.load(open("/tmp/qftmb/work/commutation_transforms.json"))
order = ["None", "Hadamard-layer", "FSFT (DST)", "FFFT (DFT)", "AQFT2", "AQFT3", "QFT", "FracQFT-a05"]
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.1))
w = 0.15
for k, m in enumerate(MODELS):
    xs = np.arange(len(order)) + (k - 2) * w
    cf = [next(r["frac_commuting"] for r in CT if r["model"] == m and r["transform"] == t) for t in order]
    qf = [next(r["frac_qwc"] for r in CT if r["model"] == m and r["transform"] == t) for t in order]
    ax[0].bar(xs, cf, w, label=SHORT[m]); ax[1].bar(xs, qf, w)
for a, t, yl in zip(ax, ["Pairs that commute", "Pairs measurable in one setting"],
                    ["fraction commuting", "fraction qubit-wise commuting"]):
    a.axhline(0.5, color="k", ls="--", lw=1.0)
    a.text(0.02, 0.52, "random-operator baseline (50\\%)", transform=a.get_yaxis_transform(),
           fontsize=6, va="bottom")
    a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=32, fontsize=6.5, ha="right")
    a.set_title(t, fontsize=8.5); a.set_ylabel(yl); a.set_ylim(0, 1.05)
ax[0].legend(fontsize=6.5, ncol=2)
fig.suptitle("Every transform destroys the Hamiltonian's commutation structure ($n=4$)", fontsize=9)
save(fig, "C2_commutation_vs_transform")

# ---- C3: where the conflicts sit ----
CJ = json.load(open("/tmp/qftmb/work/commutation.json"))
fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.9))
for m in MODELS:
    d = CJ[m]["8"] if "8" in CJ[m] else CJ[m][8]
    ax[0].plot(range(1, 9), d["per_qubit_conflicts"], "o-", ms=4, lw=1.1, label=SHORT[m])
    ax[1].plot(range(1, 9), d["per_qubit_anticommuting"], "o-", ms=4, lw=1.1)
for a, t in zip(ax, ["All basis conflicts per qubit", "Anticommuting conflicts per qubit"]):
    a.set_xlabel("qubit index (1 = chain edge)"); a.set_ylabel("conflicting term pairs")
    a.set_title(t, fontsize=8.5)
ax[0].legend(fontsize=6.5)
fig.suptitle("Basis conflicts live on the interior of the chain, not the edges ($n=8$)", fontsize=9)
save(fig, "C3_conflict_location")
print("commutation figures done")
